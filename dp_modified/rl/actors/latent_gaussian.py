"""Conditional Gaussian actors over standard coordinates for frozen flows."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from dp_modified.core.density import standard_normal_log_prob
from dp_modified.core.types import Condition


@dataclass(frozen=True)
class LatentGaussianConfig:
    """Validated MLP and log-standard-deviation bounds."""

    hidden_dims: tuple[int, ...] = (256, 256)
    log_std_min: float = -5.0
    log_std_max: float = 2.0

    def __post_init__(self) -> None:
        """Validate positive widths and finite bounds containing zero."""

        if not self.hidden_dims or any(width <= 0 for width in self.hidden_dims):
            raise ValueError("latent_base.hidden_dims must contain positive widths.")
        if not math.isfinite(self.log_std_min) or not math.isfinite(self.log_std_max):
            raise ValueError("latent_base log_std bounds must be finite.")
        if self.log_std_min >= self.log_std_max or self.log_std_min > 0.0 or self.log_std_max < 0.0:
            raise ValueError("latent_base log_std bounds must be ordered and contain zero.")


class LatentGaussianActor(nn.Module):
    """Conditioned diagonal Gaussian in the flow's standard coordinates."""

    def __init__(self, input_dim: int, action_shape: tuple[int, int], config: LatentGaussianConfig) -> None:
        """Construct a Gaussian predictor whose initial transform is identity.

        Args:
            input_dim: Flattened width of the encoder's global condition.
            action_shape: Executed horizon and action width ``(Ta,Da)``.
            config: Hidden widths and finite bounds containing log-std zero.

        Returns:
            None. The final linear layer is initialized to zero.
        """

        super().__init__()
        if input_dim <= 0 or any(value <= 0 for value in action_shape):
            raise ValueError("latent Gaussian dimensions must be positive.")
        self.action_shape = action_shape
        self.config = config
        layers: list[nn.Module] = []
        width = input_dim
        for hidden in config.hidden_dims:
            layers.extend((nn.Linear(width, hidden), nn.GELU()))
            width = hidden
        output = nn.Linear(width, 2 * action_shape[0] * action_shape[1])
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.network = nn.Sequential(*layers)

    def forward(self, condition: Condition) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict a diagonal Gaussian in standard-coordinate space.

        Args:
            condition: Encoder output with floating ``global_cond`` shaped
                ``(B,...)``, whose non-batch dimensions flatten to input_dim.

        Returns:
            Floating mean and bounded log-standard-deviation tensors, each
            ``(B,Ta,Da)`` on the condition device and dtype.
        """

        if condition.global_cond is None or condition.global_cond.ndim < 2:
            raise ValueError("latent Gaussian actor requires condition.global_cond.")
        features = condition.global_cond.reshape(condition.global_cond.shape[0], -1)
        values = self.network(features)
        values = values.reshape(condition.global_cond.shape[0], 2, *self.action_shape)
        mu, log_std = values[:, 0], values[:, 1].clamp(self.config.log_std_min, self.config.log_std_max)
        return mu, log_std


__all__ = ["LatentGaussianActor", "LatentGaussianConfig", "standard_normal_log_prob"]
