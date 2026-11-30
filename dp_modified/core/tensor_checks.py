"""Runtime tensor shape checks with explicit error messages."""

from __future__ import annotations

import torch


def require_rank(tensor: torch.Tensor, rank: int, name: str) -> None:
    """Require a tensor to have exactly `rank` dimensions."""

    if tensor.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}, got shape {tuple(tensor.shape)}.")


def require_same_shape(left: torch.Tensor, right: torch.Tensor, left_name: str, right_name: str) -> None:
    """Require two tensors to have identical shapes."""

    if tuple(left.shape) != tuple(right.shape):
        raise ValueError(
            f"{left_name} and {right_name} must have the same shape, "
            f"got {tuple(left.shape)} and {tuple(right.shape)}."
        )


def require_action_trajectory(tensor: torch.Tensor, name: str = "action") -> None:
    """Require an action trajectory tensor with shape `(B, T, Da)`."""

    require_rank(tensor, 3, name)


def require_batch_time_first(tensor: torch.Tensor, name: str) -> None:
    """Require a tensor to have at least batch and time dimensions."""

    if tensor.ndim < 2:
        raise ValueError(f"{name} must have at least batch and time dimensions, got {tuple(tensor.shape)}.")
