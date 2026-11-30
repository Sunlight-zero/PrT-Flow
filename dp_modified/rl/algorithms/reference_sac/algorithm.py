"""Reference SAC algorithm implementing the neutral RL lifecycle."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import cast

import torch
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule
from torchrl.objectives import SACLoss, SoftUpdate

from dp_modified.policy.protocols import EnvironmentPolicy, EvaluationPolicy
from dp_modified.core.policy_artifacts import PolicyArtifactTemplate
from dp_modified.rl.algorithms.reference_sac.models import (
    GaussianEvaluationPolicy,
    GaussianReferenceActor,
    GaussianChunkCollectionPolicy,
    TensorDictActionCriticAdapter,
)
from dp_modified.rl.algorithms.reference_sac.options import ReferenceSACOptions
from dp_modified.rl.contracts.action import BoundedActionSpec
from dp_modified.rl.contracts.collection import CollectedBatch
from dp_modified.rl.contracts.training import RLDataPipelineArtifact, RLDataPipelineCheckpoint, RLTrainingHost
from dp_modified.rl.contracts.types import RLUpdateResult, MetricValue
from dp_modified.rl.data.replay import ReplayBufferFactory, sample_replay
from dp_modified.rl.algorithms.sac_flow.replay_batch import SACFlowReplay


class ReferenceSACAlgorithm:
    """Standard SAC with single-step or source-backed joint action replay."""

    def __init__(
        self,
        *,
        observation_dim: int,
        observation_key: str,
        action_spec: BoundedActionSpec,
        options: ReferenceSACOptions,
        device: torch.device,
        horizon: int = 1,
        sequence_replay: SACFlowReplay | None = None,
    ) -> None:
        """Construct actor, critics, replay, entropy optimizer, and target updater.

        Args:
            observation_dim: Width of the selected flat observation field.
            observation_key: Field name below ``observation``.
            action_spec: Flat bounded TorchRL action specification.
            options: Reference-SAC-owned algorithm and replay settings.
            device: Device hosting networks, losses, and sampled updates.
            horizon: Joint Gaussian action steps; flat spec has width ``H*Da``.
            sequence_replay: Shared source/online H-step replay, or single-step replay.

        Returns:
            None.
        """

        self.device = device
        self.observation_key = observation_key
        self.horizon = horizon
        self.sequence_replay = sequence_replay
        self.offline_iteration = 0
        if (options.offline_updates > 0 or horizon > 1) and sequence_replay is None:
            raise ValueError("Offline/chunk SAC requires a sequence replay source")
        action_spec = action_spec.to(device)
        action_dim = int(action_spec.shape[-1])
        self.actor = GaussianReferenceActor(
            observation_dim,
            action_spec,
            options.actor_hidden_dims,
            observation_key=("observation", observation_key),
            log_std_min=options.log_std_min,
            log_std_max=options.log_std_max,
        ).to(device)
        q_module = TensorDictModule(
            TensorDictActionCriticAdapter(observation_dim, action_dim, options.critic_hidden_dims),
            in_keys=[("observation", observation_key), "action"],
            out_keys=["state_action_value"],
        ).to(device)
        self._q_module = q_module
        self.loss_module = SACLoss(
            self.actor.actor,
            q_module,
            num_qvalue_nets=2,
            action_spec=action_spec,
            alpha_init=options.alpha_init,
            target_entropy=-float(action_dim),
            delay_qvalue=True,
            delay_actor=False,
            reduction="none" if sequence_replay is not None else "mean",
        ).to(device)
        self.loss_module.set_keys(action="action", reward="reward", done="done", terminated="terminated")
        self.loss_module.make_value_estimator(gamma=options.gamma ** horizon)
        self.soft_update = SoftUpdate(self.loss_module, tau=options.tau)
        self.actor_optimizer = torch.optim.Adam(self.loss_module.actor_network_params.parameters(), lr=options.actor_learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.loss_module.qvalue_network_params.parameters(), lr=options.critic_learning_rate)
        self.alpha_optimizer = torch.optim.Adam([self.loss_module.log_alpha], lr=options.alpha_learning_rate)
        self.replay = ReplayBufferFactory.build(options.replay)
        self.options = options
        self.update_steps = 0
        self._evaluation_policy = GaussianEvaluationPolicy(self.actor, observation_key=observation_key, horizon=horizon)
        self._collection_policy = GaussianChunkCollectionPolicy(self.actor, horizon) if horizon > 1 else self.actor

    @property
    def collection_policy(self) -> EnvironmentPolicy:
        """Return the actor used by the TorchRL collection adapter.

        Returns:
            Bounded Gaussian environment policy.
        """

        return self._collection_policy

    @property
    def evaluation_policy(self) -> EvaluationPolicy:
        """Return actor-only deterministic evaluation policy.

        Returns:
            Unified single-step evaluation wrapper.
        """

        return self._evaluation_policy

    @property
    def policy_artifact_template(self) -> PolicyArtifactTemplate | None:
        """Reference SAC has no portable SAC-Flow artifact descriptor."""

        return None

    def run(self, host: RLTrainingHost) -> None:
        """Run standard SAC offline updates, then primitive online collection.

        Args:
            host: Shared lifecycle host owning counters, evaluations and saves.

        Returns:
            None after the finite collector budget is exhausted.
        """

        for iteration in range(self.offline_iteration, self.options.offline_updates):
            run_step = iteration + 1
            host.record_update(self.update_once(), run_step=run_step, stage="offline", stage_step=run_step)
            self.offline_iteration = run_step
            host.commit_safe_step(run_step=run_step, stage="offline", stage_step=run_step,
                                  force_evaluation=run_step == self.options.offline_updates)

        for collected in host.collect():
            if not isinstance(collected, CollectedBatch):
                raise TypeError("Reference SAC host collection must yield CollectedBatch.")
            batch_frames = int(collected.transitions.batch_size[0])
            self.ingest(collected.transitions)
            online_step = host.progress.env_steps + batch_frames
            ready = (online_step >= self.options.min_replay_size
                     if self.sequence_replay is not None else len(self.replay) >= self.options.min_replay_size)
            update_count = self.options.updates_per_batch if ready else 0
            run_step = self.options.offline_updates + online_step
            for _ in range(update_count):
                result = self.update_once()
                host.record_update(result, run_step=run_step, stage="online", stage_step=online_step)
                host.synchronize_collection_policy()
            host.commit_safe_step(
                run_step=run_step,
                stage="online",
                stage_step=online_step,
                env_steps=batch_frames,
                collected_batches=1,
                consumed=collected.consumed_rows(),
            )

    def ingest(self, transitions: TensorDictBase | CollectedBatch) -> None:
        """Append canonical primitive transitions to owned replay.

        Args:
            transitions: Canonical float32 observation ``(N,D)`` and action
                ``(N,Da)`` tensors, next reward ``(N,1)``, boolean terminated/
                truncated ``(N,1)`` and int64 collector trajectory IDs. May be
                wrapped in a collection receipt. Source replay retains raw
                rewards, mask=not terminated and both episode boundary flags.

        Returns:
            None after all primitive rows are appended.
        """

        if isinstance(transitions, CollectedBatch):
            transitions = transitions.transitions
        if self.sequence_replay is not None:
            for index in range(int(transitions.batch_size[0])):
                terminated = bool(transitions.get(("next", "terminated"))[index].item())
                truncated = bool(transitions.get(("next", "truncated"))[index].item())
                self.sequence_replay.add_transition(
                    observation=transitions.get(("observation", self.observation_key))[index].cpu().numpy(),
                    action=transitions.get("action")[index].cpu().numpy(),
                    reward=float(transitions.get(("next", "reward"))[index].item()),
                    mask=float(not terminated), terminal=float(terminated or truncated),
                    next_observation=transitions.get(("next", "observation", self.observation_key))[index].cpu().numpy(),
                    trajectory_id=int(transitions.get(("collector", "trajectory_id"))[index].item()),
                )
            return
        self.replay.extend(transitions)

    def update_once(self) -> RLUpdateResult:
        """Perform one SAC update and return finite metrics.

        Returns:
            Actor, critic, entropy, gradient, and counter metrics.
        """

        self._validate_temperature_optimizer()
        valid: torch.Tensor | None = None
        if self.sequence_replay is None:
            batch = sample_replay(self.replay).to(self.device)
        else:
            sequence = self.sequence_replay.sample().to(self.device)
            valid = sequence.valid[:, -1]
            batch = TensorDict({
                ("observation", self.observation_key): sequence.observations,
                "action": sequence.actions.flatten(1),
                ("next", "observation", self.observation_key): sequence.next_observations[:, -1],
                ("next", "reward"): sequence.rewards[:, -1, None],
                ("next", "terminated"): (sequence.masks[:, -1, None] == 0),
                ("next", "done"): (sequence.terminals[:, -1, None] != 0),
            }, batch_size=[sequence.batch_size], device=self.device)
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.alpha_optimizer.zero_grad(set_to_none=True)
        losses = self.loss_module(batch)
        if valid is not None:
            # Physical-source windows can cross episode boundaries. Match the
            # shared protocol's H-step critic validity, retaining batch mean.
            losses["loss_qvalue"] = (losses["loss_qvalue"].reshape(-1) * valid).mean()
            losses["loss_actor"] = losses["loss_actor"].mean()
            losses["loss_alpha"] = losses["loss_alpha"].mean()
        losses["loss_actor"].backward(retain_graph=True)
        actor_grad_norm = self._gradient_norm(self.loss_module.actor_network_params.parameters())
        self.actor_optimizer.step()
        losses["loss_qvalue"].backward(retain_graph=True)
        critic_grad_norm = self._gradient_norm(self.loss_module.qvalue_network_params.parameters())
        self.critic_optimizer.step()
        losses["loss_alpha"].backward()
        self.alpha_optimizer.step()
        self._validate_temperature_optimizer()
        self.soft_update.step()
        self.update_steps += 1
        values: dict[str, MetricValue] = {
            "train/actor_loss": self._scalar(losses["loss_actor"]),
            "train/critic_loss": self._scalar(losses["loss_qvalue"]),
            "train/alpha_loss": self._scalar(losses["loss_alpha"]),
            "train/alpha": self._scalar(losses["alpha"]),
            "train/entropy": self._scalar(losses["entropy"]),
            "train/actor_grad_norm": actor_grad_norm,
            "train/critic_grad_norm": critic_grad_norm,
            "train/updates": self.update_steps,
        }
        if not all(torch.isfinite(torch.tensor(value)) for value in values.values() if not isinstance(value, int)):
            raise FloatingPointError(f"Reference SAC produced non-finite metrics: {values}")
        return RLUpdateResult(metrics=values, optimizer_steps=3)

    def _validate_temperature_optimizer(self) -> None:
        """Reject hidden nonfinite Adam temperature state before committing.

        Args:
            None; inspects scalar tensor state owned by ``alpha_optimizer``.

        Returns:
            None when state is finite or not initialized. Raises
            ``FloatingPointError`` on overflow, even if logged losses and the
            temperature parameter are still finite.
        """
        state = self.alpha_optimizer.state.get(self.loss_module.log_alpha, {})
        tensors = [value for value in state.values() if isinstance(value, torch.Tensor)]
        # Adam keeps its step counter on CPU even for CUDA parameters.
        if not all(torch.isfinite(value).all().item() for value in tensors):
            raise FloatingPointError("Reference SAC temperature optimizer has non-finite state")

    def policy_state_dict(self) -> Mapping[str, object]:
        """Return only actor parameters for standalone evaluation.

        Returns:
            Mapping containing one actor state dictionary.
        """

        return {"actor": self.actor.state_dict()}

    def algorithm_state_dict(self) -> Mapping[str, object]:
        """Return critics, entropy, optimizers, and algorithm counter state.

        Returns:
            Private SAC state without duplicate public actor parameters.
        """

        loss_state = {
            key: value
            for key, value in self.loss_module.state_dict().items()
            if not key.startswith("actor_network_params.")
        }
        return {
            "loss": loss_state,
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "update_steps": self.update_steps,
            "offline_iteration": self.offline_iteration,
        }

    def data_pipeline_checkpoint(self) -> RLDataPipelineCheckpoint:
        """Return versioned replay state for the full-state artifact."""

        if self.sequence_replay is not None:
            return RLDataPipelineCheckpoint(
                state={"schema_version": 2, "replay": self.sequence_replay.state_dict()},
                artifacts={key: RLDataPipelineArtifact(path=path, copy_mode="byte_exact")
                           for key, path in self.sequence_replay.artifact_paths().items()},
            )
        return RLDataPipelineCheckpoint(
            state={"schema_version": 1, "replay": self.replay.state_dict()},
            artifacts={},
        )

    def load_policy_state_dict(self, state: Mapping[str, object]) -> None:
        """Load actor-only state and reject a malformed policy payload.

        Args:
            state: Mapping containing the standalone actor state.
        """

        actor_state = state.get("actor")
        if not isinstance(actor_state, Mapping):
            raise ValueError("Reference SAC policy_state is missing actor state.")
        self.actor.load_state_dict(actor_state)

    def load_algorithm_state_dict(self, state: Mapping[str, object]) -> None:
        """Load private SAC state and optimizer state.

        Args:
            state: Compatible loss, optimizer, and update-counter payload.
        """

        loss_state = state.get("loss")
        if not isinstance(loss_state, Mapping):
            raise ValueError("Reference SAC algorithm state is missing loss state.")
        current_loss_state = self.loss_module.state_dict()
        saved_entropy = loss_state.get("_target_entropy")
        if (not isinstance(saved_entropy, torch.Tensor)
                or not torch.equal(saved_entropy.cpu(), self.loss_module.target_entropy.cpu())):
            raise ValueError("Reference SAC checkpoint target entropy differs from joint action dimension")
        expected_private_keys = {
            key for key in current_loss_state if not key.startswith("actor_network_params.")
        }
        received_keys = set(loss_state)
        missing = sorted(expected_private_keys - received_keys)
        unexpected = sorted(received_keys - expected_private_keys)
        if missing or unexpected:
            raise ValueError(
                "Reference SAC algorithm loss state is incompatible: "
                f"missing={missing}, unexpected={unexpected}."
            )
        merged_loss_state = dict(current_loss_state)
        merged_loss_state.update(loss_state)
        self.loss_module.load_state_dict(merged_loss_state)
        for name, optimizer in (("actor_optimizer", self.actor_optimizer), ("critic_optimizer", self.critic_optimizer), ("alpha_optimizer", self.alpha_optimizer)):
            optimizer_state = state.get(name)
            if not isinstance(optimizer_state, Mapping):
                raise ValueError(f"Reference SAC algorithm state is missing {name}.")
            optimizer.load_state_dict(optimizer_state)
        update_steps = state.get("update_steps", 0)
        if not isinstance(update_steps, int):
            raise ValueError("Reference SAC update_steps must be an integer.")
        self.update_steps = update_steps
        offline = state.get("offline_iteration", 0)
        if not isinstance(offline, int) or not 0 <= offline <= min(self.options.offline_updates, update_steps):
            raise ValueError("Reference SAC offline_iteration is incompatible")
        self.offline_iteration = offline

    def load_data_pipeline_checkpoint(self, checkpoint: RLDataPipelineCheckpoint | None) -> None:
        """Restore replay state or fail fast when an artifact is invalid.

        Args:
            checkpoint: Schema-tagged replay state or ``None`` when no artifact
                was configured.
        """

        if checkpoint is None:
            return
        if self.sequence_replay is not None:
            replay_state = checkpoint.state.get("replay")
            if checkpoint.state.get("schema_version") != 2 or not isinstance(replay_state, Mapping):
                raise ValueError("Reference SAC sequence replay state schema is invalid")
            self.sequence_replay.load_state_dict(
                replay_state, artifacts={key: item.path for key, item in checkpoint.artifacts.items()} or None,
            )
            return
        if checkpoint.artifacts:
            raise ValueError("Reference SAC does not accept external replay artifacts.")
        state = checkpoint.state
        if state.get("schema_version") != 1 or not isinstance(state.get("replay"), Mapping):
            raise ValueError("Reference SAC replay state schema is invalid.")
        self.replay.load_state_dict(cast(dict[str, object], state["replay"]))

    def close_data_pipeline(self) -> None:
        """Flush owned sequence replay, if present; return None."""
        if self.sequence_replay is not None:
            self.sequence_replay.close()

    @staticmethod
    def _gradient_norm(parameters: Iterable[torch.Tensor]) -> float:
        """Return finite global L2 gradient norm."""

        squared = torch.zeros((), dtype=torch.float32)
        for parameter in parameters:
            if parameter.grad is not None:
                squared = squared + parameter.grad.detach().float().pow(2).sum().cpu()
        return float(squared.sqrt().item())

    @staticmethod
    def _scalar(value: torch.Tensor) -> float:
        """Convert a scalar TorchRL metric to a detached Python float."""

        return float(value.detach().float().cpu().item())
