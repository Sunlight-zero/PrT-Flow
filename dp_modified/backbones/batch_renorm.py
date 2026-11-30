"""Batch renormalization used by the SAC-Flow from-scratch networks."""

from __future__ import annotations

import torch
from typing import cast
from torch import nn


class BatchRenorm(nn.Module):
    """Normalize the final feature axis with checkpointed running statistics."""

    def __init__(self, width: int, *, momentum: float = 0.99, warmup: int = 100_000) -> None:
        """Construct normalization for width features and warmup training calls."""

        super().__init__()
        self.momentum = momentum
        self.warmup = warmup
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.register_buffer("running_mean", torch.zeros(width))
        self.register_buffer("running_var", torch.ones(width))
        self.register_buffer("steps", torch.zeros((), dtype=torch.int64))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Apply batch normalization and detached renormalization corrections.

        Args:
            value: Floating activations ``(...,D)``; all leading axes form the
                minibatch and ``D`` is the configured feature width.

        Returns:
            Same-shaped/dtype activations. Training uses batch moments and,
            after warmup, ``((x-mean)/sqrt(var+eps))*r+d`` before the learned
            affine transform. Clipped ``r`` and ``d`` are constants for AD;
            epsilon remains inside the batch standard deviation throughout.
            Evaluation uses checkpointed running moments without updating them.
        """

        epsilon = 1.0e-3
        if not self.training:
            return cast(torch.Tensor, (value - self.running_mean) * torch.rsqrt(self.running_var + epsilon) * self.weight + self.bias)
        axes = tuple(range(value.ndim - 1))
        mean = value.mean(dim=axes)
        variance = (value.square().mean(dim=axes) - mean.square()).clamp_min(0.0)
        normalized = (value - mean) * torch.rsqrt(variance + epsilon)
        if int(self.steps.item()) >= self.warmup:
            running_std = (self.running_var + epsilon).sqrt()
            ratio = ((variance + epsilon).sqrt() / running_std).detach().clamp(1.0 / 3.0, 3.0)
            shift = ((mean - self.running_mean) / running_std).detach().clamp(-5.0, 5.0)
            # Batch Renormalization's affine correction (Ioffe, Algorithm 1).
            # Rewriting it through sqrt(var) both loses epsilon and makes the
            # zero-variance VJP singular, even for finite constant activations.
            normalized = normalized * ratio + shift
        with torch.no_grad():
            self.running_mean.lerp_(mean.detach(), 1.0 - self.momentum)
            self.running_var.lerp_(variance.detach(), 1.0 - self.momentum)
            self.steps.add_(1)
        return normalized * self.weight + self.bias
