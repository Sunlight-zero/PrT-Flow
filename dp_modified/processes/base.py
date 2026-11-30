"""Base interface for generative action trajectory processes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn

from dp_modified.backbones.base import ActionBackbone
from dp_modified.core.types import Condition, LossOutput, SampleOutput


@dataclass(frozen=True)
class ReparameterizedDensitySampleOutput:
    """Differentiable trajectory and the process-declared action density.

    This is the legacy full-trajectory output.  Processes with a prediction
    horizon larger than the executed horizon must expose the dedicated
    :class:`ExactExecutedMarginalProcess` capability below instead of placing
    a prefix marginal in ``real_action_log_prob``.
    """

    trajectory: torch.Tensor
    real_action_log_prob: torch.Tensor
    chain: list[torch.Tensor] | None
    pre_terminal_log_prob: torch.Tensor | None = None
    pre_terminal_trajectory: torch.Tensor | None = None
    terminal_real_forward_log_det: torch.Tensor | None = None
    terminal_canonical_mismatch_count: torch.Tensor | None = None
    terminal_endpoint_surrogate_count: torch.Tensor | None = None
    terminal_canonical_mismatch_max_abs_input: torch.Tensor | None = None
    executed_trajectory: torch.Tensor | None = None
    lookahead_trajectory: torch.Tensor | None = None
    executed_log_prob: torch.Tensor | None = None
    joint_real_log_prob: torch.Tensor | None = None
    executed_terminal_real_forward_log_det: torch.Tensor | None = None
    lookahead_terminal_real_forward_log_det: torch.Tensor | None = None
    executed_canonical_mismatch_count: torch.Tensor | None = None
    lookahead_canonical_mismatch_count: torch.Tensor | None = None
    executed_endpoint_surrogate_count: torch.Tensor | None = None
    lookahead_endpoint_surrogate_count: torch.Tensor | None = None


@dataclass(frozen=True)
class ExecutedMarginalSampleOutput:
    """Differentiable executable block and its exact marginal log density.

    Args:
        executed_action: Bounded normalized executed actions with shape
            ``(B,Ta,Da)``.  This is the only action tensor consumed by SAC.
        executed_log_prob: Exact reparameterized ``log p(u|condition)`` with
            shape ``(B,)``.  It is not a sliced full-joint density.
    """

    executed_action: torch.Tensor
    executed_log_prob: torch.Tensor


@runtime_checkable
class StandardNoiseSamplingProcess(Protocol):
    """Forward evaluation from explicit standard Gaussian coordinates.

    Implementations also used with a density capability must account for the
    standard-normal coordinate density and every subsequent Jacobian in that
    capability's log probability. This seam preserves forward evaluation
    semantics when an RL adapter changes the coordinate distribution.
    """

    def sample_from_initial_noise(
        self,
        backbone: ActionBackbone,
        initial_noise: torch.Tensor,
        condition: Condition,
        *,
        return_chain: bool = False,
    ) -> SampleOutput:
        """Evaluate the full action map from supplied standard coordinates.

        Args:
            backbone: Abstract action map used by the process.
            initial_noise: Floating standard coordinates ``(B,Tp,Da)`` on the
                backbone device, before any process-owned base transformation.
            condition: Batch-aligned encoder condition tensors.
            return_chain: Whether to include intermediate trajectories.

        Returns:
            Full normalized trajectory ``(B,Tp,Da)`` and forward-only metrics,
            with the same deployment semantics as ``sample_evaluation``.
        """

        ...


@runtime_checkable
class ReparameterizedDensityProcess(Protocol):
    """Optional process capability for differentiable continuous sampling."""

    def sample_reparameterized_with_log_prob(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        initial_noise: torch.Tensor | None = None,
    ) -> ReparameterizedDensitySampleOutput:
        """Sample a normalized trajectory and return the declared exact density."""

        ...

    def sampling_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return explicitly process-owned trainable sampling parameters."""

        ...


class RepresentedActionDensitySample(Protocol):
    """Sample fields whose density refers to the returned floating action."""

    @property
    def trajectory(self) -> torch.Tensor:
        """Return normalized actions with shape ``(B,Tp,Da)``."""

        ...

    @property
    def log_prob(self) -> torch.Tensor:
        """Return whole-trajectory log density with shape ``(B,)``."""

        ...


@runtime_checkable
class RepresentedActionDensityProcess(Protocol):
    """Optional sampling capability for exact represented-action densities."""

    def sample_with_log_prob(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        initial_noise: torch.Tensor | None = None,
        return_chain: bool = False,
    ) -> RepresentedActionDensitySample:
        """Sample ``(B,Tp,Da)`` actions and their represented ``(B,)`` density."""

        ...


@runtime_checkable
class DensitySupportProcess(Protocol):
    """Optional read-only support mask for arbitrary normalized action density."""

    def density_support_mask(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Return bool (B,) support for float normalized (B,Tp,Da), without clipping."""
        ...


@runtime_checkable
class ArbitraryActionDensityProcess(Protocol):
    """Optional capability for exact density evaluation at a fixed action.

    Sampling a reparameterized action and evaluating the density of an
    arbitrary represented action are deliberately separate capabilities. PPO
    needs the latter because every update must keep the rollout action fixed
    while differentiating the current policy density.
    """

    def log_prob(
        self,
        backbone: ActionBackbone,
        trajectory: torch.Tensor,
        condition: Condition,
    ) -> torch.Tensor:
        """Return exact per-sample density for normalized ``(B,Tp,Da)`` actions."""

        ...


@runtime_checkable
class ExactExecutedMarginalProcess(Protocol):
    """Explicit process capability for an exact executable-block marginal.

    The method names and dedicated output are intentionally distinct from the
    ordinary full-trajectory reparameterized process.  A structurally similar
    process that only reports a joint density therefore cannot be accepted as
    an executed marginal by the SAC adapter.
    """

    @property
    def executed_action_steps(self) -> int:
        """Return the number of action tokens represented by the marginal."""

        ...

    def sample_executed_with_log_prob(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        initial_noise: torch.Tensor | None = None,
    ) -> ExecutedMarginalSampleOutput:
        """Sample only ``u`` and return its exact reparameterized density."""

        ...

    def executed_distribution_parameters(
        self,
        backbone: ActionBackbone,
    ) -> tuple[nn.Parameter, ...]:
        """Return only trainable parameters that can change ``p(u|condition)``."""

        ...

class GenerativeProcess(nn.Module):
    """Method-specific action generation process."""

    def sampling_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return process-owned actor sampling parameters, empty by default."""

        return tuple(parameter for parameter in self.parameters() if parameter.requires_grad)

    def training_loss(
        self,
        backbone: ActionBackbone,
        clean_action: torch.Tensor,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
    ) -> LossOutput:
        """Compute process-specific training loss."""

        raise NotImplementedError

    @torch.no_grad()
    def sample(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        return_chain: bool = False,
    ) -> SampleOutput:
        """Generate an action trajectory."""

        raise NotImplementedError

    @torch.no_grad()
    def sample_evaluation(
        self,
        backbone: ActionBackbone,
        shape: torch.Size,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        return_chain: bool = False,
    ) -> SampleOutput:
        """Generate the process's evaluation trajectory.

        Args:
            backbone: Action backbone used by the process.
            shape: Requested action trajectory shape ``(B,Tp,Da)``.
            condition: Batch-aligned policy condition.
            generator: Optional caller-owned evaluation random-number stream.
            return_chain: Whether to retain intermediate process states.

        Returns:
            A :class:`SampleOutput` using the ordinary sampler by default.
            Processes with a source-specific evaluation protocol may override
            this method without changing training or collection sampling.
        """

        return self.sample(
            backbone,
            shape,
            condition,
            generator=generator,
            return_chain=return_chain,
        )
