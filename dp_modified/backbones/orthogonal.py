"""Geometry helpers for orthogonal action-map backbones."""

from __future__ import annotations

import torch


def special_orthogonal_matrix(parameter: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a differentiable special-orthogonal matrix and its transpose.

    Args:
        parameter: A floating-point square matrix ``M`` with shape ``(d,d)``.
            The returned matrix is ``H = exp(M - M.T)`` and remains connected
            to ``parameter`` for autograd.

    Returns:
        A pair ``(H, H.T)``. Both tensors have shape ``(d,d)``, the same dtype
        and device as ``parameter``, and ``H`` lies in ``SO(d)`` up to floating
        point error.

    Raises:
        ValueError: If ``parameter`` is not a rank-2 square floating tensor.
    """

    if parameter.ndim != 2:
        raise ValueError(f"rotation parameter must be rank 2, got shape {tuple(parameter.shape)}.")
    if parameter.shape[0] != parameter.shape[1]:
        raise ValueError(
            "rotation parameter must be square, "
            f"got shape {tuple(parameter.shape)}."
        )
    if not parameter.is_floating_point():
        raise ValueError(f"rotation parameter must use a floating dtype, got {parameter.dtype}.")
    skew = parameter - parameter.transpose(0, 1)
    matrix = torch.matrix_exp(skew)
    return matrix, matrix.transpose(0, 1)


def special_orthogonal_matrices(parameters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct independent SO(d) frames with one batched matrix exponential.

    Args:
        parameters: Floating tensor ``(H,d,d)`` containing ``H`` independent
            unconstrained square matrices. Autograd remains connected to every
            matrix, including when this tensor was stacked from Parameters.

    Returns:
        ``(R, R.transpose(-2,-1))``, both ``(H,d,d)`` with the input dtype and
        device, where ``R[h] = exp(M[h] - M[h].T)``. No frames are cached.

    Raises:
        ValueError: If the input is not a nonempty rank-3 floating tensor of
            square matrices.
    """
    if parameters.ndim != 3 or parameters.shape[0] == 0:
        raise ValueError(f"rotation parameters must have nonempty shape (H,d,d), got {tuple(parameters.shape)}.")
    if parameters.shape[-2] != parameters.shape[-1]:
        raise ValueError(f"rotation parameters must be square, got shape {tuple(parameters.shape)}.")
    if not parameters.is_floating_point():
        raise ValueError(f"rotation parameters must use a floating dtype, got {parameters.dtype}.")
    skew = parameters - parameters.transpose(-2, -1)
    matrices = torch.matrix_exp(skew)
    return matrices, matrices.transpose(-2, -1)


__all__ = ["special_orthogonal_matrix", "special_orthogonal_matrices"]
