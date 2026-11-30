"""Backbone interface for action trajectory models."""

from __future__ import annotations

import torch
import torch.nn as nn

from dp_modified.core.types import Condition


class ActionBackbone(nn.Module):
    """Network that predicts a process-specific target for action trajectories."""

    @property
    def has_learned_step_noise(self) -> bool:
        """Return whether predict_distribution supplies a learned noise scale.

        Returns: False for the default deterministic velocity interface.
            Distribution-producing subclasses must declare their learned scale.
        """
        return False

    def forward(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        extra_times: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return a tensor with the same shape as `trajectory`."""

        raise NotImplementedError

    def predict_distribution(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return a velocity and optional learned transition log standard deviation.

        Args:
            trajectory: Float32 noisy actions ``(B,Tp,Da)``.
            time: Float32 flow times ``(B,)``.
            condition: Model-owned condition with batch dimension B.

        Returns:
            Shape-preserving velocity and optional float32 ``(B,Tp,Da)``
            log standard deviation. Deterministic backbones return ``None``.
        """

        return self(trajectory, time, condition), None
