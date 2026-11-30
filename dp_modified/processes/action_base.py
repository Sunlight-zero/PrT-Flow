"""Stateless Gaussian action bases with exact coordinate-change densities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from dp_modified.core.density import standard_normal_log_prob


@dataclass(frozen=True)
class StandardNormalActionBaseConfig:
    """Configuration for an independent standard-normal action base."""


ActionBaseConfig = StandardNormalActionBaseConfig


@dataclass(frozen=True)
class ActionBaseOutput:
    """Action-base coordinates and their per-sample log probability.

    ``trajectory`` has floating shape ``(B,Tp,Da)`` and is the coordinate
    passed to the deterministic local-flow chain.  ``log_prob`` has shape
    ``(B,)`` and is the exact density of that trajectory under the selected
    base, with the same dtype and device as ``trajectory``.
    """

    trajectory: torch.Tensor
    log_prob: torch.Tensor


class ActionBaseDistribution(ABC):
    """Narrow interface for deterministic base-coordinate transforms.

    Implementations do not own random state or trainable parameters.  The
    process creates standard Gaussian coordinates exactly once and supplies
    them to :meth:`from_standard_noise`.
    """

    @abstractmethod
    def from_standard_noise(self, standard_noise: torch.Tensor) -> ActionBaseOutput:
        """Transform standard Gaussian coordinates into base action coordinates.

        Args:
            standard_noise: Floating standard Gaussian coordinates with shape
                ``(B,Tp,Da)``.  All three dimensions must be positive.

        Returns:
            An :class:`ActionBaseOutput` whose trajectory has the same shape,
            dtype, and device and whose log probability has shape ``(B,)``.
        """

        raise NotImplementedError

    @abstractmethod
    def log_prob(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact base density of action coordinates.

        Args:
            trajectory: Floating base-coordinate tensor with shape
                ``(B,Tp,Da)`` and positive dimensions.

        Returns:
            Exact per-sample log probability with shape ``(B,)`` and matching
            dtype/device.
        """

        raise NotImplementedError


class StandardNormalActionBase(ActionBaseDistribution):
    """Independent standard-normal action coordinates."""

    def __init__(self, config: StandardNormalActionBaseConfig | None = None) -> None:
        """Construct a parameter-free standard-normal base.

        Args:
            config: Optional empty standard-normal configuration. ``None``
                selects the same default configuration.

        Returns:
            ``None``; the object owns no parameters, buffers, or RNG state.
        """

        self.config = StandardNormalActionBaseConfig() if config is None else config
        if not isinstance(self.config, StandardNormalActionBaseConfig):
            raise ValueError(
                "StandardNormalActionBase requires StandardNormalActionBaseConfig, "
                f"got {type(self.config).__name__}."
            )

    def from_standard_noise(self, standard_noise: torch.Tensor) -> ActionBaseOutput:
        """Return standard coordinates unchanged with their Gaussian density.

        Args:
            standard_noise: Floating tensor with shape ``(B,Tp,Da)``.

        Returns:
            The same tensor as ``trajectory`` and its summed standard-normal
            log probability with shape ``(B,)``.
        """

        _validate_action_base_tensor(standard_noise, "standard_noise")
        return ActionBaseOutput(
            trajectory=standard_noise,
            log_prob=standard_normal_log_prob(standard_noise),
        )

    def log_prob(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Evaluate the summed standard-normal density.

        Args:
            trajectory: Floating tensor with shape ``(B,Tp,Da)``.

        Returns:
            Per-sample log probability with shape ``(B,)``.
        """

        _validate_action_base_tensor(trajectory, "trajectory")
        return standard_normal_log_prob(trajectory)


def build_action_base(config: ActionBaseConfig) -> ActionBaseDistribution:
    """Build the stateless action-base implementation for typed config.

    Args:
        config: Standard-normal base configuration.

    Returns:
        A parameter-free :class:`ActionBaseDistribution` selected by ``config``.

    Raises:
        ValueError: If ``config`` is not one of the fixed action-base types.
    """

    if isinstance(config, StandardNormalActionBaseConfig):
        return StandardNormalActionBase(config)
    raise ValueError(f"Unsupported action base config {type(config).__name__}.")


def _validate_action_base_tensor(value: torch.Tensor, name: str) -> None:
    """Validate one action-base tensor's floating ``(B,Tp,Da)`` contract.

    Args:
        value: Candidate action-coordinate tensor.
        name: Field name used in the validation error.

    Returns:
        ``None`` after confirming rank, positive dimensions, and floating
        dtype.

    Raises:
        ValueError: If the candidate violates the action-base tensor contract.
    """

    if value.ndim != 3:
        raise ValueError(f"{name} must have shape (B,Tp,Da), got {tuple(value.shape)}.")
    if any(size <= 0 for size in value.shape):
        raise ValueError(f"{name} must have positive (B,Tp,Da) dimensions, got {tuple(value.shape)}.")
    if not value.is_floating_point():
        raise ValueError(f"{name} must use a floating dtype, got {value.dtype}.")


__all__ = [
    "ActionBaseConfig",
    "ActionBaseDistribution",
    "ActionBaseOutput",
    "StandardNormalActionBaseConfig",
    "build_action_base",
]
