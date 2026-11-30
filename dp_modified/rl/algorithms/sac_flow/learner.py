"""SAC-Flow losses, joint network optimizer, alpha, and target updates."""

from __future__ import annotations

from dp_modified.rl.contracts.types import RLUpdateResult

from collections.abc import Mapping
import math

import torch
from torch import nn

from dp_modified.backbones.base import ActionBackbone
from dp_modified.core.types import Condition
from dp_modified.rl.critics import ActionCritic, ActionCriticInput, frozen_copy, soft_update_module
from dp_modified.rl.algorithms.sac_flow.options import SACFlowOptions, SACFlowUpdateMode
from dp_modified.rl.algorithms.sac_flow.process import SACFlowActorOperator
from dp_modified.rl.algorithms.sac_flow.learner_utils import gradient_norm, parameters_frozen
from dp_modified.rl.algorithms.sac_flow.replay import SACFlowSequenceBatch


class SACFlowLearner:
    """Own SAC-Flow actor/critic/alpha optimization and exact update order."""

    def __init__(
        self,
        actor: ActionBackbone,
        critic: ActionCritic,
        operator: SACFlowActorOperator,
        options: SACFlowOptions,
        *,
        horizon: int,
        observation_dim: int,
        action_dim: int,
        device: torch.device,
        seed: int,
        observation_key: str = "state",
    ) -> None:
        """Construct trainable networks, target critic, optimizers, and RNG.

        Args:
            actor: Flow-G/T backbone whose output preserves ``(B,H,Da)``.
            critic: Trainable twin-Q critic receiving flattened chunks.
            operator: Algorithm-private actor operator used by every actor
                likelihood call.
            options: Validated SAC-Flow options; ``target_entropy`` is the
                desired ``H=-E[log pi]``.
            observation_dim: Flat observation width.
            horizon: Number of action tokens generated per critic/actor call.
            action_dim: Per-step action width.
            observation_key: ModelSpec field name passed to the canonical
                policy condition encoder.
            device: Device hosting all learner tensors.
            seed: Seed for the method-owned training RNG.
        """

        self.actor = actor
        self.critic = critic
        self.target_critic = frozen_copy(critic).to(device)
        self.operator = operator
        self.options = options
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        if not observation_key:
            raise ValueError("SAC-Flow observation_key must be non-empty.")
        self.observation_key = observation_key
        if horizon <= 0:
            raise ValueError("SAC-Flow horizon must be positive.")
        self.horizon = horizon
        self.device = device
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(int(seed))
        network_parameters = list(self.actor.parameters()) + list(self.critic.parameters())
        if options.weight_decay > 0.0:
            self.network_optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                network_parameters,
                lr=options.learning_rate,
                weight_decay=options.weight_decay,
            )
        else:
            self.network_optimizer = torch.optim.Adam(network_parameters, lr=options.learning_rate)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(options.sac_alpha), device=device, dtype=torch.float32))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=options.alpha_learning_rate)
        self.update_steps = 0
        self.policy_ema_updates = 0
        self._policy_ema_state: dict[str, torch.Tensor] | None = None
        self.target_critic.requires_grad_(False)

    @property
    def alpha(self) -> torch.Tensor:
        """Return positive learnable entropy coefficient."""

        return self.log_alpha.exp()

    def update(
        self,
        batch: SACFlowSequenceBatch,
        *,
        mode: SACFlowUpdateMode,
        actor_supervision_batch: SACFlowSequenceBatch | None = None,
        update_actor: bool = True,
    ) -> RLUpdateResult:
        """Perform one source ``update`` or ``online_update``.

        Args:
            batch: Float32 SAC-Flow sequence batch.
            mode: ``"offline"`` for BC actor loss, ``"offline_online"`` for
                the paired SAC update during offline pretraining, or ``"online"``
                for the SAC update after environment collection begins. The two
                paired modes use their phase-specific actor-MSE coefficients;
                ``offline_online`` optionally removes its actor SAC term while
                retaining the actor commit, alpha update, and soft TD critic.
                Pure BC ``offline`` steps leave alpha and its Adam moments
                unchanged because only paired and online steps sample entropy.
            actor_supervision_batch: Independent static-source batch used only
                by ``source_flow_bc`` online actor supervision. The TD critic
                always consumes ``batch``.
            update_actor: Whether to commit actor and alpha updates. ``False``
                performs critic-only warmup while preserving learner counters.

        Returns:
            Finite scalar metrics without a logging namespace and the number
            of optimizer calls executed by this update (network plus optional
            temperature). Metrics do not determine runtime counters.

        Raises:
            FloatingPointError: If a loss, gradient, alpha, or parameter is
                non-finite.
        """

        if mode not in {"offline", "offline_online", "online"}:
            raise ValueError(
                "SAC-Flow learner mode must be offline, offline_online, or online."
            )
        if mode != "online" and actor_supervision_batch is not None:
            raise ValueError("actor_supervision_batch is supported only for online updates.")
        if mode != "online" and not update_actor:
            raise ValueError("actor freezing is supported only for online critic warmup.")
        if (
            mode == "online"
            and self.options.online_actor_supervision == "source_flow_bc"
            and update_actor
            and actor_supervision_batch is None
        ):
            raise ValueError("source_flow_bc online supervision requires a static-source batch.")
        batch = batch.to(self.device)
        condition = self.operator.condition_from_observation(
            batch.observations,
            observation_key=self.observation_key,
            generator=self.rng,
        )
        next_condition = self.operator.condition_from_observation(
            batch.next_observations[:, -1],
            observation_key=self.observation_key,
            generator=self.rng,
        )
        flat_actions = batch.actions.reshape(batch.batch_size, -1)
        valid_last = batch.valid[:, -1]
        with torch.no_grad():
            next_actions, next_log_prob = self.operator.sample_with_log_prob(
                self.actor,
                torch.Size((batch.batch_size, self.horizon, self.action_dim)),
                next_condition,
                generator=self.rng,
                noise_std=self.operator.inference_noise_std,
                deterministic=not self.options.entropy_regularization,
            )
            if self.options.entropy_regularization and next_log_prob is None:
                raise AssertionError("entropy-regularized target requires action log probability.")
            next_values = self.target_critic(
                ActionCriticInput(
                    Condition(global_cond=batch.next_observations[:, -1]),
                    next_actions,
                )
            ).values
            next_q = next_values.mean(dim=0) if self.options.q_agg == "mean" else next_values.min(dim=0).values
            soft_next_q = next_q
            if self.options.entropy_regularization:
                assert next_log_prob is not None
                soft_next_q = soft_next_q - self.alpha.detach() * next_log_prob.reshape(-1)
            target_q = batch.rewards[:, -1] + (
                self.options.gamma ** self.horizon
            ) * batch.masks[:, -1] * soft_next_q
        current_q = self.critic(
            ActionCriticInput(Condition(global_cond=batch.observations), batch.actions)
        ).values
        critic_loss = ((current_q - target_q.unsqueeze(0)).square() * valid_last.unsqueeze(0)).mean()

        if mode == "offline":
            bc_output = self.operator.flow_bc_loss(
                self.actor,
                batch.actions,
                condition,
                batch.valid,
                generator=self.rng,
            )
            actor_loss = bc_output.loss
            actor_log_prob = torch.zeros((batch.batch_size, 1), device=self.device, dtype=torch.float32)
            distill_loss = torch.zeros((), device=self.device)
            actor_q_loss = torch.zeros((), device=self.device)
            bc_loss = bc_output.loss
        else:
            sampled_actions, sampled_log_prob = self.operator.sample_with_log_prob(
                self.actor,
                torch.Size((batch.batch_size, self.horizon, self.action_dim)),
                condition,
                generator=self.rng,
                noise_std=self.operator.online_noise_std,
                deterministic=not self.options.entropy_regularization,
            )
            sampled_flat = sampled_actions.reshape(batch.batch_size, -1)
            if self.options.entropy_regularization:
                if sampled_log_prob is None:
                    raise AssertionError("entropy-regularized actor requires action log probability.")
                actor_log_prob = sampled_log_prob.reshape(batch.batch_size, 1)
            else:
                actor_log_prob = torch.zeros(
                    (batch.batch_size, 1), device=self.device, dtype=torch.float32
                )
            sample_action_mse = (sampled_flat - flat_actions).square().mean()
            anchor_bc_loss = torch.zeros((), device=self.device)
            if (
                mode == "online"
                and self.options.online_actor_supervision == "source_flow_bc"
                and update_actor
            ):
                assert actor_supervision_batch is not None
                anchor_batch = actor_supervision_batch.to(self.device)
                anchor_condition = self.operator.condition_from_observation(
                    anchor_batch.observations,
                    observation_key=self.observation_key,
                    generator=self.rng,
                )
                anchor_bc_loss = self.operator.flow_bc_loss(
                    self.actor,
                    anchor_batch.actions,
                    anchor_condition,
                    anchor_batch.valid,
                    generator=self.rng,
                ).loss
                distill_loss = anchor_bc_loss
            else:
                distill_loss = sample_action_mse
            distill_weight = (
                self.options.offline_alpha if mode == "offline_online" else self.options.online_alpha
            )
            mse_only = (
                mode == "offline_online"
                and self.options.offline_paired_actor_objective == "mse_only"
            )
            if mse_only:
                # Keep the reparameterized action graph, while excluding both
                # exact-density entropy and critic action gradients from the
                # paired offline actor objective. Alpha and the soft TD target
                # remain separate, unchanged SAC state updates.
                actor_q_loss = torch.zeros((), device=self.device)
                actor_loss = distill_weight * distill_loss
            else:
                with parameters_frozen(self.critic):
                    actor_values = self.critic(
                        ActionCriticInput(
                            Condition(global_cond=batch.observations), sampled_actions
                        )
                    ).values
                    actor_q = actor_values.mean(dim=0)
                actor_objective = actor_q
                if self.options.entropy_regularization:
                    actor_objective = actor_objective - self.alpha.detach() * actor_log_prob.reshape(-1)
                actor_q_loss = -actor_objective.mean()
                actor_loss = distill_weight * distill_loss + actor_q_loss
            bc_loss = torch.zeros((), device=self.device)

        actor_entropy = -actor_log_prob.mean()
        update_alpha = (
            update_actor
            and self.options.entropy_regularization
            and mode in {"offline_online", "online"}
        )
        alpha_loss = (
            (self.alpha * (actor_entropy.detach() - self.options.target_entropy)).mean()
            if update_alpha
            else torch.zeros((), device=self.device)
        )
        self.network_optimizer.zero_grad(set_to_none=True)
        network_loss = critic_loss + (actor_loss if update_actor else 0.0)
        self._require_finite_tensor(network_loss, "network_loss")
        network_loss.backward()
        actor_grad_norm = gradient_norm(self.actor.parameters(), device=self.device)
        critic_grad_norm = gradient_norm(self.critic.parameters(), device=self.device)
        self._require_finite_tensor(actor_grad_norm, "actor_grad_norm")
        self._require_finite_tensor(critic_grad_norm, "critic_grad_norm")
        # Source parity uses the pre-optimizer critic for the target EMA.  Doing
        # the EMA before ``optimizer.step`` is mathematically identical to
        # cloning the complete critic state and applying it afterwards, while
        # avoiding a full-device clone on every update.
        soft_update_module(self.target_critic, self.critic, tau=self.options.tau)
        self.network_optimizer.step()
        optimizer_steps = 1

        self.alpha_optimizer.zero_grad(set_to_none=True)
        self._require_finite_tensor(alpha_loss, "alpha_loss")
        if update_alpha:
            alpha_loss.backward()
            self.alpha_optimizer.step()
            optimizer_steps += 1
        self.update_steps += 1
        if update_actor:
            self._update_policy_ema()
        metric_names = (
            "critic/loss",
            "critic/q_mean",
            "critic/q_max",
            "critic/q_min",
            "critic/grad_norm",
            "actor/loss",
            "actor/bc_flow_loss",
            "actor/distill_loss",
            "actor/sample_action_mse",
            "actor/source_flow_bc_loss",
            "actor/q_loss",
            "actor/entropy",
            "actor/grad_norm",
            "alpha/loss",
            "alpha/value",
        )
        metric_values = torch.stack(
            (
                critic_loss.detach(),
                current_q.detach().mean(),
                current_q.detach().max(),
                current_q.detach().min(),
                critic_grad_norm,
                actor_loss.detach(),
                bc_loss.detach(),
                distill_loss.detach(),
                (
                    sample_action_mse.detach()
                    if mode != "offline"
                    else torch.zeros((), device=self.device)
                ),
                (
                    anchor_bc_loss.detach()
                    if mode != "offline"
                    else torch.zeros((), device=self.device)
                ),
                actor_q_loss.detach(),
                actor_entropy.detach(),
                actor_grad_norm,
                alpha_loss.detach(),
                self.alpha.detach(),
            )
        )
        self._require_finite_tensor(metric_values, "metrics")
        metric_scalars = metric_values.cpu().tolist()
        metrics = {name: float(value) for name, value in zip(metric_names, metric_scalars, strict=True)}
        metrics["optimizer/update_step"] = float(self.update_steps)
        metrics["actor/policy_ema_updates"] = float(self.policy_ema_updates)
        metrics["actor/distill_weight"] = float(
            0.0
            if mode == "offline"
            else self.options.offline_alpha
            if mode == "offline_online"
            else self.options.online_alpha
        )
        metrics["actor/objective_mse_only"] = float(
            mode == "offline_online"
            and self.options.offline_paired_actor_objective == "mse_only"
        )
        metrics["actor/update_enabled"] = float(update_actor)
        metrics["actor/supervision_source_flow_bc"] = float(
            mode == "online" and self.options.online_actor_supervision == "source_flow_bc"
        )
        metrics["entropy/regularization_enabled"] = float(
            self.options.entropy_regularization
        )
        metrics["alpha/update_enabled"] = float(update_alpha)
        metrics["alpha/log_value"] = float(self.log_alpha.detach())
        metrics["alpha/target_entropy"] = self.options.target_entropy
        if mode == "offline":
            # A BC placeholder is not a measurement of the sampled path score.
            del metrics["actor/entropy"]
        elif self.options.entropy_regularization:
            metrics["alpha/entropy_gap"] = (
                metrics["actor/entropy"] - self.options.target_entropy
            )
        self._require_finite_mapping(metrics)
        self._require_finite_parameters()
        return RLUpdateResult(metrics=metrics, optimizer_steps=optimizer_steps)

    def state_dict(self) -> dict[str, object]:
        """Return the learner's complete resumable state.

        Returns:
            Critic/target tensor states, scalar float32 log_alpha, PyTorch
            network/alpha optimizer states, update counters, optional policy
            EMA tensors, uint8 generator state, and the temperature rule.
            The actor itself is stored by the algorithm's policy artifact.
        """

        return {
            "schema_version": 1,
            "temperature_update_rule": self.options.temperature_update_rule,
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "network_optimizer": self.network_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "update_steps": self.update_steps,
            "policy_ema": (
                None
                if self.options.policy_ema_decay is None
                else {
                    "module_state": self.policy_ema_state_dict(),
                    "updates": self.policy_ema_updates,
                }
            ),
            "rng_state": self.rng.get_state(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore learner state without changing its temperature semantics.

        Args:
            state: Mapping produced by state_dict, with float32 network and
                scalar log_alpha tensors, optimizer states, counters and RNG.
                A missing temperature rule denotes the established default;
                it cannot identify an older isolated erroneous implementation.

        Returns:
            None after restoring state. A different temperature rule is
            rejected before mutating any network or optimizer tensors.
        """

        if state.get("schema_version") != 1:
            raise ValueError("unsupported SAC-Flow learner state schema.")
        if state.get("temperature_update_rule", "entropy_target") != self.options.temperature_update_rule:
            raise ValueError("SAC-Flow learner temperature_update_rule differs from the checkpoint.")
        for name, module in (("critic", self.critic), ("target_critic", self.target_critic)):
            value = state.get(name)
            if not isinstance(value, Mapping):
                raise ValueError(f"SAC-Flow learner state is missing {name}.")
            module.load_state_dict(value)
        log_alpha = state.get("log_alpha")
        if not isinstance(log_alpha, torch.Tensor) or tuple(log_alpha.shape) != tuple(self.log_alpha.shape):
            raise ValueError("SAC-Flow learner log_alpha state is incompatible.")
        self.log_alpha.data.copy_(log_alpha.to(self.device))
        for name, optimizer in (("network_optimizer", self.network_optimizer), ("alpha_optimizer", self.alpha_optimizer)):
            value = state.get(name)
            if not isinstance(value, Mapping):
                raise ValueError(f"SAC-Flow learner state is missing {name}.")
            optimizer.load_state_dict(value)
        update_steps = state.get("update_steps")
        if not isinstance(update_steps, int) or update_steps < 0:
            raise ValueError("SAC-Flow learner update_steps must be a non-negative integer.")
        self._load_policy_ema(state.get("policy_ema"), update_steps=update_steps)
        rng_state = state.get("rng_state")
        if not isinstance(rng_state, torch.Tensor):
            raise ValueError("SAC-Flow learner state is missing RNG state.")
        self.update_steps = update_steps
        self.rng.set_state(rng_state)
        self.target_critic.requires_grad_(False)
        self._require_finite_parameters()

    @torch.no_grad()
    def _update_policy_ema(self) -> None:
        """Update a shadow actor without changing training or collection.

        The first update strictly after ``policy_ema_start_update`` copies the
        live actor. Later updates apply the configured fixed decay to every
        floating tensor and copy non-floating buffers exactly.

        Returns:
            None. Only the detached shadow tensors and counter are changed.
        """

        decay = self.options.policy_ema_decay
        if decay is None or self.update_steps <= self.options.policy_ema_start_update:
            return
        live_state = self.actor.state_dict()
        if self._policy_ema_state is None:
            self._policy_ema_state = {
                name: tensor.detach().clone() for name, tensor in live_state.items()
            }
        else:
            if set(live_state) != set(self._policy_ema_state):
                raise RuntimeError("SAC-Flow policy EMA keys differ from the live actor.")
            for name, live in live_state.items():
                shadow = self._policy_ema_state[name]
                if shadow.shape != live.shape or shadow.dtype != live.dtype:
                    raise RuntimeError(
                        f"SAC-Flow policy EMA tensor {name!r} differs from the live actor."
                    )
                if live.is_floating_point() or live.is_complex():
                    shadow.mul_(decay).add_(live.detach(), alpha=1.0 - decay)
                else:
                    shadow.copy_(live.detach())
        self.policy_ema_updates += 1

    def policy_ema_state_dict(self) -> Mapping[str, torch.Tensor] | None:
        """Return a detached clone of the initialized shadow actor.

        Returns:
            Actor module state suitable for an evaluation-only checkpoint
            export, or ``None`` before the first eligible update.
        """

        if self._policy_ema_state is None:
            return None
        return {name: tensor.detach().clone() for name, tensor in self._policy_ema_state.items()}

    def _load_policy_ema(self, value: object, *, update_steps: int) -> None:
        """Restore and validate optional shadow actor state.

        Args:
            value: Serialized ``policy_ema`` mapping or ``None``.
            update_steps: Restored learner update count used to distinguish a
                legitimately uninitialized shadow from a missing state.

        Returns:
            None after restoring detached tensors and the update counter.
        """

        if self.options.policy_ema_decay is None:
            if value is not None:
                raise ValueError("SAC-Flow learner unexpectedly contains policy_ema.")
            self._policy_ema_state = None
            self.policy_ema_updates = 0
            return
        if not isinstance(value, Mapping):
            raise ValueError("SAC-Flow learner is missing configured policy_ema state.")
        module_state = value.get("module_state")
        updates = value.get("updates")
        if not isinstance(updates, int) or isinstance(updates, bool) or updates < 0:
            raise ValueError("SAC-Flow learner policy_ema update count is invalid.")
        if updates == 0:
            if module_state is not None or update_steps > self.options.policy_ema_start_update:
                raise ValueError("SAC-Flow learner policy_ema is unexpectedly uninitialized.")
            self._policy_ema_state = None
            self.policy_ema_updates = 0
            return
        if not isinstance(module_state, Mapping):
            raise ValueError("SAC-Flow learner initialized policy_ema lacks module state.")
        live_state = self.actor.state_dict()
        if set(module_state) != set(live_state):
            raise ValueError("SAC-Flow learner policy_ema keys differ from the live actor.")
        restored: dict[str, torch.Tensor] = {}
        for name, live in live_state.items():
            shadow = module_state[name]
            if (
                not isinstance(shadow, torch.Tensor)
                or shadow.shape != live.shape
                or shadow.dtype != live.dtype
            ):
                raise ValueError(
                    f"SAC-Flow learner policy_ema tensor {name!r} is incompatible."
                )
            restored[name] = shadow.detach().to(device=live.device).clone()
        self._policy_ema_state = restored
        self.policy_ema_updates = updates

    @staticmethod
    def _require_finite_tensor(value: torch.Tensor, name: str) -> None:
        """Raise when a scalar/tensor contains non-finite values."""

        if not bool(torch.isfinite(value).all().item()):
            raise FloatingPointError(f"SAC-Flow {name} is non-finite.")

    @staticmethod
    def _require_finite_value(value: float, name: str) -> None:
        """Raise when a scalar diagnostic is non-finite."""

        if not math.isfinite(value):
            raise FloatingPointError(f"SAC-Flow {name} is non-finite.")

    @classmethod
    def _require_finite_mapping(cls, values: Mapping[str, float]) -> None:
        """Validate every scalar diagnostic."""

        for name, value in values.items():
            cls._require_finite_value(float(value), name)

    def _require_finite_parameters(self) -> None:
        """Fail if any learner parameter is non-finite, with exact fallback."""

        values: list[torch.Tensor] = []
        for module in (self.actor, self.critic, self.target_critic):
            for parameter in module.parameters():
                values.append(parameter.detach().reshape(-1))
        values.append(self.log_alpha.detach().reshape(-1))
        if not bool(torch.isfinite(torch.cat(values)).all().item()):
            for module_name, module in (("actor", self.actor), ("critic", self.critic), ("target_critic", self.target_critic)):
                for name, parameter in module.named_parameters():
                    self._require_finite_tensor(parameter.detach(), f"{module_name}.{name}")
            self._require_finite_tensor(self.log_alpha.detach(), "log_alpha")

__all__ = ["SACFlowLearner"]
