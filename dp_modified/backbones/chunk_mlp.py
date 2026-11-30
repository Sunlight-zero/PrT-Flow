"""Flattened action-chunk MLP backbone used by SAC-Flow IL."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from dp_modified.core.types import Condition


def _prepare_chunk_inputs(
    trajectory: torch.Tensor,
    time: torch.Tensor,
    condition: Condition,
    *,
    action_dim: int,
    prediction_horizon: int,
    global_cond_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate and flatten shared chunk-backbone inputs.

    Args:
        trajectory: Tensor expected as ``(B,T_p,D_a)``.
        time: Scalar or ``(B,)`` flow-time tensor.
        condition: Condition whose global field must be ``(B,D_c)``.
        action_dim: Expected per-step action width.
        prediction_horizon: Expected trajectory time width.
        global_cond_dim: Expected condition width.

    Returns:
        ``(trajectory_flat, time_column, global_cond)`` with shapes
        ``(B,T_p*D_a)``, ``(B,1)``, and ``(B,D_c)``. Dtype/device are matched
        to trajectory for safe concatenation.
    """

    if trajectory.ndim != 3:
        raise ValueError(f"trajectory must have shape (B,Tp,Da), got {tuple(trajectory.shape)}.")
    expected_trajectory = (prediction_horizon, action_dim)
    if tuple(trajectory.shape[1:]) != expected_trajectory:
        raise ValueError(
            "trajectory has the wrong chunk shape: "
            f"expected (*,{prediction_horizon},{action_dim}), got {tuple(trajectory.shape)}."
        )
    batch_size = trajectory.shape[0]
    if condition.global_cond is None:
        raise ValueError("Chunk action backbones require condition.global_cond.")
    global_cond = condition.global_cond
    if global_cond.ndim != 2 or tuple(global_cond.shape) != (batch_size, global_cond_dim):
        raise ValueError(
            "condition.global_cond must have shape "
            f"({batch_size},{global_cond_dim}), got {tuple(global_cond.shape)}."
        )
    if time.ndim == 0:
        time = time.expand(batch_size)
    if time.ndim != 1 or time.shape[0] != batch_size:
        raise ValueError(f"time must have shape ({batch_size},), got {tuple(time.shape)}.")
    return (
        trajectory.reshape(batch_size, -1),
        time.to(device=trajectory.device, dtype=trajectory.dtype).reshape(batch_size, 1),
        global_cond.to(device=trajectory.device, dtype=trajectory.dtype),
    )


def _validate_dimensions(action_dim: int, prediction_horizon: int, global_cond_dim: int) -> None:
    """Require positive dimensions for a chunk backbone constructor."""

    if action_dim <= 0 or prediction_horizon <= 0 or global_cond_dim <= 0:
        raise ValueError(
            "action_dim, prediction_horizon, and global_cond_dim must be positive; "
            f"got {action_dim}, {prediction_horizon}, {global_cond_dim}."
        )


def _activation_factory(name: str) -> Callable[[], nn.Module]:
    """Return a no-argument PyTorch activation constructor by name."""

    factories: dict[str, Callable[[], nn.Module]] = {
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "mish": nn.Mish,
        "relu": nn.ReLU,
    }
    try:
        return factories[name.lower()]
    except KeyError as error:
        raise ValueError(f"Unsupported chunk MLP activation {name!r}; choose {sorted(factories)}.") from error
