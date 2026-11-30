"""Shared temporal spectral coordinate helpers."""

from __future__ import annotations

import math

import torch


def orthonormal_dct_matrix(
    prediction_horizon: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Construct the orthonormal DCT-II matrix ``C[k,n]``.

    Args:
        prediction_horizon: Positive temporal width ``Tp``.
        device: Device on which to construct the matrix.
        dtype: Floating dtype of the returned matrix.

    Returns:
        A floating tensor with shape ``(Tp,Tp)`` satisfying ``C @ C.T = I``
        up to floating-point roundoff.

    Raises:
        ValueError: If the horizon is not positive or the dtype is not
            floating point.
    """

    if not isinstance(prediction_horizon, int) or prediction_horizon <= 0:
        raise ValueError(
            "prediction_horizon must be a positive integer, "
            f"got {prediction_horizon!r}."
        )
    if not torch.empty((), device=device, dtype=dtype).is_floating_point():
        raise ValueError(f"DCT dtype must be floating, got {dtype}.")
    indices = torch.arange(prediction_horizon, device=device, dtype=dtype)
    angles = (
        math.pi
        / float(prediction_horizon)
        * indices[:, None]
        * (indices[None, :] + 0.5)
    )
    scale = torch.full(
        (prediction_horizon,),
        math.sqrt(2.0 / float(prediction_horizon)),
        device=device,
        dtype=dtype,
    )
    scale[0] = math.sqrt(1.0 / float(prediction_horizon))
    return scale[:, None] * torch.cos(angles)
