"""Density helpers shared by invertible action-map processes."""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn.functional as F


def standard_normal_log_prob(value: torch.Tensor) -> torch.Tensor:
    """Sum standard-normal element log density over all non-batch axes.

    Args:
        value: Floating tensor whose first dimension is the batch dimension.

    Returns:
        A floating tensor with shape ``(B,)`` and the same dtype and device as
        ``value``.
    """

    if value.ndim < 1:
        raise ValueError("value must have a batch dimension.")
    if not value.is_floating_point():
        raise ValueError(f"value must use a floating dtype, got {value.dtype}.")
    log_two_pi = math.log(2.0 * math.pi)
    result = (-0.5 * (value.square() + log_two_pi)).reshape(value.shape[0], -1).sum(dim=1)
    return cast(torch.Tensor, result)


def stable_tanh_log_abs_det_jacobian(value: torch.Tensor) -> torch.Tensor:
    """Return elementwise stable log absolute derivative of ``tanh``.

    The stable softplus form remains finite for large-magnitude inputs, unlike
    ``log(1 - tanh(value) ** 2)``.
    """

    result = 2.0 * (math.log(2.0) - value - F.softplus(-2.0 * value))
    return cast(torch.Tensor, result)


__all__ = ["standard_normal_log_prob", "stable_tanh_log_abs_det_jacobian"]
