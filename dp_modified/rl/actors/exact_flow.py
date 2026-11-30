"""Generic reparameterized distribution adapter for canonical policies."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from dp_modified.core.density import standard_normal_log_prob
from dp_modified.core.types import ActionOutput, Condition, ObsBatch, SampleOutput
from dp_modified.backbones.base import ActionBackbone
from dp_modified.rl.actors.latent_gaussian import LatentGaussianActor
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy
from dp_modified.policy.protocols import PolicyRolloutSpec
from dp_modified.processes.base import (
    ArbitraryActionDensityProcess,
    ExactExecutedMarginalProcess,
    ReparameterizedDensityProcess,
    StandardNoiseSamplingProcess,
)
from dp_modified.rl.contracts.distribution import ReparameterizedActionSample


class ExactFlowActionDistribution:
    """Use an explicit process density capability without task branches.

    A block-triangular process follows the dedicated executed-marginal path
    and samples only ``u``. Ordinary processes follow the separate ``Tp == Ta``
    full-density compatibility path. No trajectory slicing is used to infer
    an executed density.
    """

    def __init__(self, policy: VisuomotorPolicy) -> None:
        """Bind one continuous canonical policy after structural validation."""

        process = policy.process
        executed_process: ExactExecutedMarginalProcess | None = None
        full_process: ReparameterizedDensityProcess | None = None
        if isinstance(process, ExactExecutedMarginalProcess):
            executed_process = process
            density_steps = process.executed_action_steps
        elif isinstance(process, ReparameterizedDensityProcess):
            full_process = process
            density_steps = policy.horizon.pred_steps
            if policy.horizon.pred_steps != policy.horizon.action_steps:
                raise ValueError(
                    "SAC action distribution requires an explicit exact executed-marginal "
                    "capability when Tp != Ta; ordinary compatibility requires Tp == Ta."
                )
        else:
            raise TypeError(
                "policy.process must implement either ExactExecutedMarginalProcess "
                "or the ordinary ReparameterizedDensityProcess."
            )
        if not isinstance(density_steps, int) or density_steps <= 0:
            raise ValueError("process density horizon must be a positive integer.")
        if policy.horizon.action_steps != density_steps:
            raise ValueError(
                "SAC action distribution requires the process density horizon to equal Ta; "
                f"got density_steps={density_steps}, Ta={policy.horizon.action_steps}."
            )
        if policy.horizon.pred_steps not in {density_steps, 2 * density_steps}:
            raise ValueError(
                "SAC action distribution supports either Tp == Ta or the declared two-block "
                f"Tp=2*Ta layout; got Tp={policy.horizon.pred_steps}, Ta={density_steps}."
            )
        self.policy = policy
        self.process = process
        self._executed_process = executed_process
        self._full_process = full_process
        self.density_steps = density_steps
        latent_actor = getattr(policy, "latent_actor", None)
        if latent_actor is not None and not isinstance(latent_actor, LatentGaussianActor):
            raise TypeError("policy.latent_actor must be a LatentGaussianActor when present.")
        self._latent_actor = latent_actor
        if latent_actor is not None and not isinstance(process, StandardNoiseSamplingProcess):
            raise TypeError("latent actor requires the standard-noise evaluation sampling capability.")
        if executed_process is not None or latent_actor is not None:
            self._freeze_non_executed_policy_parameters()

    def rsample_action(
        self,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        initial_noise: torch.Tensor | None = None,
    ) -> ReparameterizedActionSample:
        """Sample ``(B,Ta,Da)`` actions and the process-declared exact density.

        The explicit BTL capability receives only ``Ta`` standard coordinates
        and returns explicitly named ``executed_action`` and
        ``executed_log_prob`` fields. The ordinary compatibility path accepts
        only a full-density process whose prediction horizon already equals
        ``Ta``.

        Args:
            condition: Batch-aligned floating encoder condition tensors.
            generator: RNG used when initial_noise is omitted.
            initial_noise: Optional float32 standard noise ``(B,Ta,Da)``.
                With a latent actor this is epsilon, before its Gaussian map.

        Returns:
            Float32 normalized executed actions ``(B,Ta,Da)`` and exact joint
            log density ``(B,)``. A latent actor replaces only the standard
            coordinate density; spectral, flow and terminal Jacobians remain.
        """

        batch = _condition_batch(condition)
        action_shape = torch.Size((batch, self.policy.horizon.action_steps, self.policy.action_dim))
        latent_eps = initial_noise
        latent_mu: torch.Tensor | None = None
        latent_log_std: torch.Tensor | None = None
        if self._latent_actor is not None:
            mu, log_std = self._latent_actor(condition)
            latent_mu, latent_log_std = mu, log_std
            if latent_eps is None:
                reference = mu
                latent_eps = torch.randn(reference.shape, device=reference.device, dtype=reference.dtype, generator=generator)
            if tuple(latent_eps.shape) != tuple(mu.shape):
                raise ValueError("latent Gaussian initial_noise must match (B,Ta,Da).")
            z = mu + log_std.exp() * latent_eps
            latent_eps = z
        if self._executed_process is not None:
            executed_output = self._executed_process.sample_executed_with_log_prob(
                self.policy.backbone,
                action_shape,
                condition,
                generator=generator,
                initial_noise=latent_eps,
            )
            action = executed_output.executed_action
            log_prob = executed_output.executed_log_prob
        else:
            full_process = self._full_process
            if full_process is None:
                raise AssertionError("ordinary exact-flow process capability was not retained.")
            full_output = full_process.sample_reparameterized_with_log_prob(
                self.policy.backbone,
                action_shape,
                condition,
                generator=generator,
                initial_noise=latent_eps,
            )
            if tuple(full_output.trajectory.shape) != tuple(action_shape):
                raise ValueError(
                    "ordinary full-density process must return exactly the requested Tp == Ta shape; "
                    f"got {tuple(full_output.trajectory.shape)} vs {tuple(action_shape)}."
                )
            action = full_output.trajectory
            log_prob = full_output.real_action_log_prob
        if self._latent_actor is not None:
            if latent_mu is None or latent_log_std is None:
                raise AssertionError("latent Gaussian parameters were not constructed.")
            z = latent_eps
            if z is None:
                raise AssertionError("latent standard coordinates were not constructed.")
            log_q = standard_normal_log_prob((z - latent_mu) / latent_log_std.exp()) - latent_log_std.flatten(1).sum(dim=1)
            log_prob = log_prob + log_q - standard_normal_log_prob(z)
        expected_shape = (batch, self.policy.horizon.action_steps, self.policy.action_dim)
        if (
            tuple(action.shape) != expected_shape
            or action.dtype != torch.float32
            or action.device != _condition_device(condition)
            or not bool(torch.isfinite(action).all().item())
        ):
            raise ValueError(f"reparameterized action must be finite float32 with shape {expected_shape}.")
        if (
            tuple(log_prob.shape) != (batch,)
            or log_prob.dtype != torch.float32
            or log_prob.device != action.device
            or not bool(torch.isfinite(log_prob).all().item())
        ):
            raise ValueError("reparameterized executed log_prob must be finite float32 with shape (B,).")
        return ReparameterizedActionSample(normalized_action=action, log_prob=log_prob)

    def actor_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return only non-encoder parameters owned by the actor distribution.

        For an exact executed-marginal process this is the capability-declared
        u distribution set. The observation encoder remains a distinct
        learner-owned optimizer group so its configured learning rate, weight
        decay, and gradient norm apply in every encoder update mode. BTL
        lookahead/context parameters are frozen by this adapter and are never
        included. Ordinary full-density compatibility retains its existing
        non-encoder actor set.
        """

        if self._executed_process is not None:
            values = self._executed_process.executed_distribution_parameters(self.policy.backbone)
        else:
            full_process = self._full_process
            if full_process is None:
                raise AssertionError("ordinary exact-flow process capability was not retained.")
            values = (*self.policy.backbone.parameters(), *full_process.sampling_parameters())
        if self._latent_actor is not None:
            values = tuple(self._latent_actor.parameters())
        unique: list[nn.Parameter] = []
        identities: set[int] = set()
        for parameter in values:
            if not parameter.requires_grad:
                continue
            if id(parameter) not in identities:
                identities.add(id(parameter))
                unique.append(parameter)
        if not unique:
            raise ValueError("exact-flow actor parameter set must be non-empty.")
        return tuple(unique)

    def log_prob(self, condition: Condition, normalized_action: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact density of a fixed normalized action chunk.

        Args:
            condition: Batch-aligned encoder condition used by the current
                policy.
            normalized_action: Fixed normalized action chunk with shape
                ``(B,Ta,Da)``. Values are passed to the process inverse
                unchanged; represented tanh endpoints are rejected by the
                process rather than silently clamped.

        Returns:
            Differentiable exact joint/marginal log density with shape ``(B,)``.

        Raises:
            NotImplementedError: If this process does not expose arbitrary
                action inverse density evaluation.
            ValueError: If the action shape, dtype, or density output is invalid.
        """

        if self._latent_actor is not None:
            raise NotImplementedError(
                "latent Gaussian action density recomputation is not exposed by "
                "ExactFlowActionDistribution."
            )
        batch = _condition_batch(condition)
        expected = (batch, self.policy.horizon.action_steps, self.policy.action_dim)
        if (
            normalized_action.ndim != 3
            or tuple(normalized_action.shape) != expected
            or normalized_action.dtype != torch.float32
            or normalized_action.device != _condition_device(condition)
            or not bool(torch.isfinite(normalized_action).all().item())
        ):
            raise ValueError(
                "fixed normalized action must be finite float32 with shape "
                f"{expected}."
            )
        if self._full_process is not None:
            process = self._full_process
            if not isinstance(process, ArbitraryActionDensityProcess):
                raise NotImplementedError(
                    "the exact-flow process must expose explicit arbitrary-action log_prob()."
                )
            log_prob = process.log_prob(self.policy.backbone, normalized_action, condition)
        elif self._executed_process is not None:
            executed_log_prob = getattr(self._executed_process, "executed_log_prob", None)
            if not callable(executed_log_prob):
                raise NotImplementedError(
                    "the exact executed-marginal process does not expose fixed-action log_prob()."
                )
            log_prob = executed_log_prob(self.policy.backbone, normalized_action, condition)
        else:
            raise AssertionError("no exact-flow process capability was retained.")
        if (
            not isinstance(log_prob, torch.Tensor)
            or tuple(log_prob.shape) != (batch,)
            or log_prob.dtype != torch.float32
            or log_prob.device != normalized_action.device
            or not bool(torch.isfinite(log_prob).all().item())
        ):
            raise ValueError("fixed-action exact log_prob must be finite float32 with shape (B,).")
        return log_prob

    def _freeze_non_executed_policy_parameters(self) -> None:
        """Freeze BTL lookahead/context parameters at the SAC boundary."""

        executed_ids = {id(parameter) for parameter in self.actor_parameters()}
        encoder_ids = {id(parameter) for parameter in self.policy.encoder.parameters()}
        for parameter in self.policy.parameters():
            if parameter.requires_grad and id(parameter) not in executed_ids | encoder_ids:
                parameter.requires_grad_(False)


class LatentGaussianEvaluationPolicy:
    """Evaluation adapter that routes full trajectories through a latent actor."""

    def __init__(self, policy: VisuomotorPolicy, distribution: ExactFlowActionDistribution) -> None:
        """Bind a policy and its latent-aware sampling adapter.

        Args:
            policy: Canonical policy owning normalization, Flow and latent head.
            distribution: Exact executed density adapter bound to that policy.

        Returns:
            None. Evaluation RNG is created by begin_evaluation.
        """

        if distribution._latent_actor is None:
            raise ValueError("latent Gaussian evaluation requires a registered latent actor.")
        self.policy = policy
        self.distribution = distribution
        self._generator: torch.Generator | None = None

    @property
    def rollout_spec(self) -> PolicyRolloutSpec:
        """Delegate the canonical rollout contract."""

        return self.policy.rollout_spec

    def begin_evaluation(self, seed: int) -> None:
        """Create a scoped evaluation RNG.

        Args:
            seed: Non-negative seed for stochastic policy sampling.

        Returns:
            None. Subsequent predictions share the new generator.
        """

        if seed < 0:
            raise ValueError("evaluation seed must be non-negative.")
        reference = next(self.policy.backbone.parameters(), None)
        device = torch.device("cpu") if reference is None else reference.device
        self._generator = torch.Generator(device=device)
        self._generator.manual_seed(int(seed))

    def end_evaluation(self) -> None:
        """Release the scoped evaluation RNG."""

        self._generator = None

    def predict_action(self, obs: ObsBatch) -> ActionOutput:
        """Sample a full trajectory with latent-modified executed coordinates.

        Args:
            obs: Floating task observations with shape ``(B,To,...)``.

        Returns:
            Raw full predictions ``(B,Tp,Da)`` and their executable prefix
            ``(B,Ta,Da)``, using the canonical normalizer and forward sampler.
        """

        return self.policy._predict_action_with_sampler(
            obs,
            self._sample,
            generator=self._generator,
        )

    def _sample(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
    ) -> SampleOutput:
        """Draw the full noise trajectory and transform its executed prefix.

        Args:
            backbone: Abstract action map passed by the canonical policy.
            shape: Complete requested shape ``(B,Tp,Da)``.
            condition: Batch-aligned floating encoder conditions.
            generator: Evaluation RNG; two-block policies draw each block
                separately to preserve the canonical sampling order.

        Returns:
            Full normalized forward-evaluation SampleOutput. Only executed
            standard coordinates receive the conditional Gaussian transform.
        """

        actor = self.distribution._latent_actor
        if actor is None:
            raise AssertionError("latent actor disappeared from evaluation adapter.")
        reference = condition.global_cond
        if reference is None:
            raise ValueError("latent evaluation requires global_cond.")
        mu, log_std = actor(condition)
        batch, prediction_steps, action_dim = shape
        action_steps = self.policy.horizon.action_steps
        if prediction_steps == 2 * action_steps:
            executed_eps = torch.randn(
                (batch, action_steps, action_dim), device=reference.device, dtype=reference.dtype, generator=generator
            )
            lookahead_eps = torch.randn(
                (batch, action_steps, action_dim), device=reference.device, dtype=reference.dtype, generator=generator
            )
            executed = mu + log_std.exp() * executed_eps
            initial_noise = torch.cat((executed, lookahead_eps), dim=1)
        elif prediction_steps == action_steps:
            eps = torch.randn(shape, device=reference.device, dtype=reference.dtype, generator=generator)
            initial_noise = mu + log_std.exp() * eps
        else:
            raise ValueError("latent evaluation requires Tp == Ta or Tp == 2*Ta.")
        process = self.policy.process
        if not isinstance(process, StandardNoiseSamplingProcess):
            raise TypeError("latent evaluation requires the standard-noise sampling capability.")
        sampler = cast(StandardNoiseSamplingProcess, process)
        return sampler.sample_from_initial_noise(backbone, initial_noise, condition)

    @property
    def training(self) -> bool:
        """Delegate module mode to the underlying canonical policy."""

        return self.policy.training

    def eval(self) -> "LatentGaussianEvaluationPolicy":
        """Set the underlying policy to evaluation mode and return this adapter."""

        self.policy.eval()
        return self

    def train(self, mode: bool = True) -> "LatentGaussianEvaluationPolicy":
        """Set the underlying policy's module mode.

        Args:
            mode: True for training augmentation, false for evaluation.

        Returns:
            This adapter, allowing evaluator mode restoration.
        """

        self.policy.train(mode)
        return self


def _condition_batch(condition: Condition) -> int:
    """Read the common batch size from one supported condition tensor."""

    for value in (condition.global_cond, condition.sequence_cond, condition.tokens):
        if value is not None:
            if value.ndim < 2:
                raise ValueError("condition tensors must have a batch dimension.")
            return int(value.shape[0])
    raise ValueError("condition has no tensor fields.")


def _condition_device(condition: Condition) -> torch.device:
    """Read the device from one supported condition tensor."""

    for value in (condition.global_cond, condition.sequence_cond, condition.tokens):
        if value is not None:
            return value.device
    raise ValueError("condition has no tensor fields.")


__all__ = ["ExactFlowActionDistribution", "LatentGaussianEvaluationPolicy"]
