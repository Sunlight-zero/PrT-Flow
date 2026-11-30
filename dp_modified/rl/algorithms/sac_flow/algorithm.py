"""Continuous SAC-Flow offline-to-online workflow and checkpoint state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Protocol

from tensordict import TensorDictBase

from dp_modified.core.policy_artifacts import PolicyArtifactTemplate
from dp_modified.data.normalizer import Normalizer
from dp_modified.experiment.policy_config import PolicyBuildConfig
from dp_modified.policy.protocols import EnvironmentPolicy, EvaluationPolicy
from dp_modified.policy.transfer import build_policy_transfer_state, load_policy_transfer_state
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy
from dp_modified.rl.algorithms.sac_flow.options import SACFlowOptions, SACFlowUpdateMode
from dp_modified.rl.algorithms.sac_flow.policy import SACFlowCollectionPolicy, parse_sac_flow_policy_state
from dp_modified.rl.algorithms.sac_flow.replay import (
    SACFlowReplay,
    SACFlowSequenceBatch,
    SourceSequenceSampler,
)
from dp_modified.rl.contracts.training import (
    RLDataPipelineArtifact,
    RLDataPipelineCheckpoint,
    RLTrainingHost,
)
from dp_modified.rl.contracts.types import RLUpdateResult
from dp_modified.rl.runtime.policy_initialization import PolicyInitializationReport


class _Learner(Protocol):
    """Narrow learner lifecycle used by the shared workflow."""

    def update(
        self,
        batch: SACFlowSequenceBatch,
        *,
        mode: SACFlowUpdateMode,
        actor_supervision_batch: SACFlowSequenceBatch | None = None,
        update_actor: bool = True,
    ) -> RLUpdateResult: ...
    def state_dict(self) -> dict[str, object]: ...
    def load_state_dict(self, state: Mapping[str, object]) -> None: ...


class _Operator(Protocol):
    """Read-only process plus optional action validation capability."""

    @property
    def process(self) -> object: ...


class SACFlowAlgorithm:
    """Run continuous SAC-Flow offline updates followed by online RL."""

    def __init__(
        self,
        *,
        policy: VisuomotorPolicy,
        operator: _Operator,
        policy_config: PolicyBuildConfig,
        learner: _Learner,
        replay: SACFlowReplay,
        source_anchor_sampler: SourceSequenceSampler | None = None,
        options: SACFlowOptions,
        collection_policy: SACFlowCollectionPolicy,
        evaluation_policy: VisuomotorPolicy,
        policy_artifact_template: PolicyArtifactTemplate | None,
        observation_key: str,
        action_dim: int,
        online_total_frames: int,
        initialization_report: PolicyInitializationReport | None = None,
    ) -> None:
        """Store method-owned workflow components."""

        if evaluation_policy is not policy:
            raise ValueError("SAC-Flow evaluation_policy must be the canonical policy object.")
        if online_total_frames <= 0:
            raise ValueError("SAC-Flow online_total_frames must be positive.")
        self.policy = policy
        self.operator = operator
        self.actor = policy.backbone
        self.process = operator.process
        self.policy_config = policy_config
        self.initialization_report = initialization_report
        self.learner = learner
        self.replay = replay
        self.source_anchor_sampler = source_anchor_sampler
        self.options = options
        self._collection_policy = collection_policy
        self._evaluation_policy = evaluation_policy
        self._policy_artifact_template = policy_artifact_template
        self.observation_key = observation_key
        self.action_dim = action_dim
        self.online_total_frames = int(online_total_frames)
        self.offline_iteration = 0
        self.online_iteration = 0
        self.phase = "offline" if options.training_mode == "offline_to_online" and options.offline_steps > 0 else "online"
        if (
            options.online_actor_supervision == "source_flow_bc"
            and source_anchor_sampler is None
        ):
            raise ValueError(
                "SAC-Flow source anchor sampler is required for source_flow_bc."
            )

    @property
    def collection_policy(self) -> EnvironmentPolicy:
        """Return the queueing stochastic policy used by online collection."""

        return self._collection_policy

    @property
    def evaluation_policy(self) -> EvaluationPolicy:
        """Return the shared mutable Actor evaluation policy."""

        return self.policy

    @property
    def policy_artifact_template(self) -> PolicyArtifactTemplate | None:
        """Return metadata used when serializing portable Actor state."""

        return self._policy_artifact_template

    def run(self, host: RLTrainingHost) -> None:
        """Execute configured stages without entering a disabled online phase.

        Args:
            host: Shared runtime host providing safe commits, collection and
                evaluation services. Offline updates retain their paired
                ``offline`` / ``offline_online`` learner modes.

        Returns:
            ``None`` after the offline stage when the invocation's collection
            round limit is zero, otherwise after the bounded online stage.
            A zero limit never creates a collection iterator or changes the
            offline phase label, replay capacity, or collection counters.
        """

        if self.options.training_mode == "offline_to_online":
            self._run_offline(host)
        if self.options.max_additional_collection_rounds == 0:
            return
        self._run_online(host)

    def _run_offline(self, host: RLTrainingHost) -> None:
        """Run paired offline flow and SAC updates at safe boundaries."""

        self.phase = "offline"
        for iteration in range(self.offline_iteration, self.options.offline_steps):
            before_step = getattr(self.replay, "before_offline_step", None)
            if callable(before_step):
                before_step(iteration + 1)
            batch = self.replay.sample(batch_size=self.options.batch_size)
            offline_metrics = self.learner.update(batch, mode="offline")
            run_step = iteration + 1
            host.record_update(
                _namespace_update("offline", offline_metrics),
                run_step=run_step,
                stage="offline",
                stage_step=run_step,
            )
            online_metrics = self.learner.update(batch, mode="offline_online")
            host.record_update(
                _namespace_update("offline_online", online_metrics),
                run_step=run_step,
                stage="offline",
                stage_step=run_step,
            )
            self.offline_iteration = run_step
            host.commit_safe_step(
                run_step=run_step,
                stage="offline",
                stage_step=run_step,
                force_evaluation=run_step == self.options.offline_steps,
            )

    def _run_online(self, host: RLTrainingHost) -> None:
        """Collect transitions, append them, and apply source UTD updates.

        Args:
            host: Shared runtime host providing collection and safe commits.

        Returns:
            ``None`` after the collector is exhausted or this invocation's
            optional collection-round bound is reached.
        """

        self.phase = "online"
        rounds = 0
        collection_iterator = iter(host.collect())
        while (
            self.options.max_additional_collection_rounds is None
            or rounds < self.options.max_additional_collection_rounds
        ):
            try:
                collected = next(collection_iterator)
            except StopIteration:
                break
            transitions = collected.transitions
            count = int(transitions.batch_size[0])
            for index in range(count):
                self._append_transition(transitions, index)
                self.online_iteration += 1
                sample_count = self.options.batch_size * self.options.utd_ratio
                if self.online_iteration >= self.options.start_training and self.replay.can_sample(sample_count):
                    sampled = self.replay.sample(batch_size=sample_count)
                    for group in _split_batch(sampled, self.options.utd_ratio):
                        actor_enabled = (
                            self.online_iteration >= self.options.online_actor_start_step
                        )
                        if actor_enabled and self.options.online_actor_supervision == "sample_action_mse":
                            metrics = self.learner.update(group, mode="online")
                        elif not actor_enabled:
                            metrics = self.learner.update(
                                group,
                                mode="online",
                                update_actor=False,
                            )
                        else:
                            assert self.source_anchor_sampler is not None
                            anchor_batch = self.source_anchor_sampler.sample(
                                batch_size=group.batch_size
                            )
                            metrics = self.learner.update(
                                group,
                                mode="online",
                                actor_supervision_batch=anchor_batch,
                                update_actor=actor_enabled,
                            )
                        host.record_update(
                            _namespace_update("online", metrics),
                            run_step=self.options.offline_steps + self.online_iteration,
                            stage="online",
                            stage_step=self.online_iteration,
                        )
                        host.synchronize_collection_policy()
                run_step = self.options.offline_steps + self.online_iteration
                host.commit_safe_step(
                    run_step=run_step,
                    stage="online",
                    stage_step=self.online_iteration,
                    env_steps=1,
                    collected_batches=1,
                    force_evaluation=self.online_iteration == self.online_total_frames,
                    consumed=collected.consumed_rows(index, index + 1),
                )
            rounds += 1

    def _append_transition(self, transitions: TensorDictBase, index: int) -> None:
        """Append one canonical transition using source reward/mask semantics."""

        observation = transitions.get(("observation", self.observation_key))[index]
        next_observation = transitions.get(("next", "observation", self.observation_key))[index]
        action = transitions.get("action")[index]
        validate_action = getattr(self.operator, "validate_executed_action", None)
        if callable(validate_action):
            validate_action(action)
        reward = float(transitions.get(("next", "reward"))[index].reshape(-1)[0].item())
        terminated = bool(transitions.get(("next", "terminated"))[index].reshape(-1)[0].item())
        truncated = bool(transitions.get(("next", "truncated"))[index].reshape(-1)[0].item())
        trajectory_id = int(transitions.get(("collector", "trajectory_id"))[index].reshape(-1)[0].item())
        self.replay.add_transition(
            observation=observation.detach().cpu().numpy(),
            action=action.detach().cpu().numpy(),
            reward=reward,
            mask=float(not terminated),
            terminal=float(terminated or truncated),
            next_observation=next_observation.detach().cpu().numpy(),
            trajectory_id=trajectory_id,
        )

    def policy_state_dict(self) -> Mapping[str, object]:
        """Return actor-only state sufficient for standalone evaluation."""

        return {"schema_version": 2, "policy": build_policy_transfer_state(self.policy, self.policy_config)}

    def algorithm_state_dict(self) -> Mapping[str, object]:
        """Return learner, phase, counters, and collection RNG state."""

        return {
            "schema_version": 1,
            "learner": self.learner.state_dict(),
            "collection_policy": self._collection_policy.collection_state_dict(),
            "offline_iteration": self.offline_iteration,
            "online_iteration": self.online_iteration,
            "phase": self.phase,
        }

    def data_pipeline_checkpoint(self) -> RLDataPipelineCheckpoint | None:
        """Return replay metadata and run-local append-log artifact paths."""

        state: dict[str, object] = {
            "schema_version": 1,
            "replay": self.replay.state_dict(),
        }
        if self.source_anchor_sampler is not None:
            state["source_anchor_sampler"] = self.source_anchor_sampler.state_dict()
        return RLDataPipelineCheckpoint(
            state=state,
            artifacts={
                key: RLDataPipelineArtifact(path=path, copy_mode="byte_exact")
                for key, path in self.replay.artifact_paths().items()
            },
        )

    def close_data_pipeline(self) -> None:
        """Flush and release writable replay mappings owned by this workflow."""

        self.replay.close()

    def load_policy_state_dict(self, state: Mapping[str, object]) -> None:
        """Atomically restore policy state after validating action coordinates.

        Args:
            state: Schema-2 policy wrapper with module tensors and normalizer.
                Exact action statistics must match the operator's environment
                coordinates, including per-action width and affine bounds.

        Returns:
            None. Incompatible action statistics fail before any live policy
            tensor or normalizer is replaced.
        """

        policy_state = parse_sac_flow_policy_state(state)
        validate_normalizer = getattr(self.operator, "validate_action_normalizer", None)
        if callable(validate_normalizer):
            staged_normalizer = Normalizer()
            staged_normalizer.load_state_dict(policy_state["policy"]["normalizer_state"])
            validate_normalizer(staged_normalizer)
        load_policy_transfer_state(self.policy, self.policy_config, policy_state["policy"], strict=True)

    def load_algorithm_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore learner, workflow counters, and collection RNG state."""

        expected_keys = {
            "schema_version", "learner", "collection_policy", "offline_iteration", "online_iteration", "phase",
        }
        if set(state) != expected_keys or state.get("schema_version") != 1:
            raise ValueError("SAC-Flow algorithm state schema is incompatible.")
        learner = state.get("learner")
        collection = state.get("collection_policy")
        if not isinstance(learner, Mapping) or not isinstance(collection, Mapping):
            raise ValueError("SAC-Flow algorithm state is missing learner or collection policy state.")
        counters: dict[str, int] = {}
        for name in ("offline_iteration", "online_iteration"):
            value = state.get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"SAC-Flow algorithm state {name} must be non-negative integer.")
            counters[name] = value
        phase = state.get("phase")
        if phase not in {"offline", "online"}:
            raise ValueError("SAC-Flow algorithm phase must be 'offline' or 'online'.")
        self.learner.load_state_dict(learner)
        self._collection_policy.load_collection_state_dict(collection)
        self.offline_iteration = counters["offline_iteration"]
        self.online_iteration = counters["online_iteration"]
        self.phase = str(phase)

    def load_data_pipeline_checkpoint(self, checkpoint: RLDataPipelineCheckpoint | None) -> None:
        """Restore replay state and artifact paths without silent reinitialization."""

        if checkpoint is None:
            return
        replay_state = checkpoint.state.get("replay")
        if not isinstance(replay_state, Mapping):
            raise ValueError("SAC-Flow pipeline checkpoint is missing replay state.")
        self.replay.load_state_dict(
            replay_state,
            artifacts={key: artifact.path for key, artifact in checkpoint.artifacts.items()} or None,
        )
        anchor_state = checkpoint.state.get("source_anchor_sampler")
        if self.source_anchor_sampler is None:
            if anchor_state is not None:
                raise ValueError("SAC-Flow pipeline unexpectedly contains source anchor state.")
        else:
            if anchor_state is None and self.options.online_actor_supervision == "sample_action_mse":
                # Historical checkpoints predate the dormant A/B anchor RNG;
                # the baseline never consumes it, so its initial state is exact.
                return
            if not isinstance(anchor_state, Mapping):
                raise ValueError("SAC-Flow pipeline is missing source anchor sampler state.")
            self.source_anchor_sampler.load_state_dict(anchor_state)


def _namespace_update(prefix: str, result: RLUpdateResult) -> RLUpdateResult:
    """Prefix measurements while preserving learner-owned execution counts.

    Args:
        prefix: Offline, offline_online, warmup, or online metric namespace.
        result: Completed learner update with finite scalar measurements.

    Returns:
        An update with unchanged optimizer/learner counts and diagnostics.
    """

    return replace(result, metrics={f"{prefix}/{key}": value for key, value in result.metrics.items()})



def _split_batch(batch: SACFlowSequenceBatch, groups: int) -> list[SACFlowSequenceBatch]:
    """Split one sampled ``groups*B`` batch in source scan order."""

    if groups <= 0 or batch.batch_size % groups != 0:
        raise ValueError("SAC-Flow UTD batch cannot be evenly split into groups.")
    width = batch.batch_size // groups
    return [
        SACFlowSequenceBatch(
            observations=batch.observations[start : start + width],
            full_observations=batch.full_observations[start : start + width],
            actions=batch.actions[start : start + width],
            rewards=batch.rewards[start : start + width],
            masks=batch.masks[start : start + width],
            terminals=batch.terminals[start : start + width],
            valid=batch.valid[start : start + width],
            next_observations=batch.next_observations[start : start + width],
            next_actions=batch.next_actions[start : start + width],
        )
        for start in range(0, batch.batch_size, width)
    ]


__all__ = ["SACFlowAlgorithm"]
