"""Typed continuous action-distribution capabilities shared by RL algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeAlias, runtime_checkable

import torch
from torch import nn

from dp_modified.core.types import Condition


@dataclass(frozen=True)
class ReparameterizedActionSample:
    """Normalized executed action chunk and its declared marginal log density."""

    normalized_action: torch.Tensor
    log_prob: torch.Tensor


ActionDensitySample: TypeAlias = ReparameterizedActionSample


@dataclass(frozen=True)
class PolicyCoordinateSample:
    """Executed actions and their retained policy coordinates.

    ``normalized_action`` and ``coordinates`` are float32 ``(B,Ta,Da)``.
    ``log_prob`` is float32 ``(B,)`` in the coordinate space. The decoder from
    coordinates to executed actions must remain fixed during each PPO update.
    """

    normalized_action: torch.Tensor
    coordinates: torch.Tensor
    log_prob: torch.Tensor


@runtime_checkable
class PolicyCoordinateDistribution(Protocol):
    """PPO policy over retained coordinates with a deterministic decoder."""

    def sample_coordinate_action(
        self,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
    ) -> PolicyCoordinateSample:
        """Return executed chunks, sampled coordinates, and coordinate density."""

        ...

    def coordinate_log_prob(
        self,
        condition: Condition,
        coordinates: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate ``(B,)`` density at retained float32 ``(B,Ta,Da)`` coordinates."""

        ...

    def actor_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return live parameters that determine the coordinate density."""

        ...


@runtime_checkable
class ReparameterizedActionDistribution(Protocol):
    """Actor distribution seam consumed by generic SAC."""

    def rsample_action(
        self,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
        initial_noise: torch.Tensor | None = None,
    ) -> ReparameterizedActionSample:
        """Return normalized ``(B,Ta,Da)`` actions and ``(B,)`` declared density.

        For a block-triangular ``Tp=2*Ta`` policy this density is the exact
        ``log p(u|condition)`` marginal; a sliced full-joint density is never
        accepted by this protocol.
        """

        ...

    def actor_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return non-encoder trainable actor/sampling parameters.

        The canonical SAC learner owns the policy encoder in its distinct
        encoder optimizer group. Implementations must not include encoder
        parameters here, so actor hyperparameters are never applied to them.
        """

        ...


@runtime_checkable
class FixedActionDensityDistribution(Protocol):
    """Optional capability for differentiable fixed-action PPO densities.

    The protocol deliberately says nothing about a policy backbone, process,
    flow, or network family.  A composition adapter owns those details and
    exposes only the normalized action-chunk coordinate contract required by
    clipped PPO.
    """

    def sample_actions(
        self,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw chunks without requiring their density at each decision.

        Args:
            condition: Batch-aligned policy condition tensors.
            generator: Optional caller-owned sampling random stream.

        Returns:
            Float32 normalized ``(B,Ta,Da)`` represented actions. A collector
            must evaluate their density under the unchanged policy before
            yielding the rollout to any optimizer.
        """

        ...

    def sample_action(
        self,
        condition: Condition,
        *,
        generator: torch.Generator | None = None,
    ) -> ActionDensitySample:
        """Sample normalized ``(B,Ta,Da)`` chunks and their ``(B,)`` density.

        PPO does not require pathwise differentiability through sampling.
        The returned density must describe the exact represented chunk.
        """

        ...

    def actor_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return live non-encoder parameters that determine this density."""

        ...

    def log_prob(
        self,
        condition: Condition,
        normalized_action: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate a differentiable whole-chunk density at fixed actions.

        Args:
            condition: Batch-aligned policy condition tensors.
            normalized_action: Fixed normalized action chunks with shape
                ``(B,Ta,Da)``. The adapter owns their coordinate semantics.

        Returns:
            Whole-chunk log density ``(B,)`` in the action tensor dtype/device.
        """

        ...


PPOPolicyDistribution: TypeAlias = FixedActionDensityDistribution | PolicyCoordinateDistribution


def ppo_log_prob(
    distribution: PPOPolicyDistribution,
    condition: Condition,
    normalized_action: torch.Tensor,
    coordinates: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate PPO density in the probability space recorded at collection.

    Args:
        distribution: Fixed-action or explicit-coordinate PPO distribution.
        condition: Batch-aligned deterministic policy condition.
        normalized_action: Executed float32 action chunks ``(B,Ta,Da)``.
        coordinates: Retained float32 policy coordinates ``(B,Ta,Da)`` for a
            coordinate distribution, absent for fixed-action distributions.

    Returns:
        Differentiable whole-chunk log density with shape ``(B,)``.

    Raises:
        ValueError: If coordinates are missing or supplied in the wrong space.
    """

    if isinstance(distribution, PolicyCoordinateDistribution):
        if coordinates is None:
            raise ValueError("coordinate PPO requires collection-time coordinates.")
        return distribution.coordinate_log_prob(condition, coordinates)
    if coordinates is not None:
        raise ValueError("fixed-action PPO must not consume policy coordinates.")
    return distribution.log_prob(condition, normalized_action)

__all__ = [
    "ActionDensitySample",
    "FixedActionDensityDistribution",
    "PPOPolicyDistribution",
    "PolicyCoordinateDistribution",
    "PolicyCoordinateSample",
    "ReparameterizedActionDistribution",
    "ReparameterizedActionSample",
    "ppo_log_prob",
]
