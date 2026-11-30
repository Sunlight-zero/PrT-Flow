"""Shared finite RQS tensor core for invertible action-map backbones."""

from __future__ import annotations

import torch

from dp_modified.backbones.rqs_kernels import rqs_geometry_tensor
from dp_modified.backbones.scalar_maps import StepParameterizedRationalQuadraticSplineScalarMap


def rqs_map_forward(
    inputs: torch.Tensor, raw: torch.Tensor,
    scalar: StepParameterizedRationalQuadraticSplineScalarMap, *,
    compute_logdet: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map floating (B,D) inputs using scaled (B,D,3*bins+1) raw geometry.

    Args:
        inputs: Scalar coordinates on the raw tensor's device/dtype.
        raw: Step-scaled bounded rates, with learned endpoint derivatives.
        scalar: Shared spline geometry settings.
        compute_logdet: Compute scalar log derivatives when true; otherwise
            skip the derivative formula and return a zero placeholder.

    Returns:
        Values and elementwise forward log derivatives, both (B,D). The second
        tensor is zero when compute_logdet is false. Outside the tail interval
        the map is identity. Internal knots use the left bin, matching the
        existing scalar inverse.
    """
    widths, heights, derivatives, cumx, cumy = rqs_geometry_tensor(
        raw, bins=scalar.bins, tail_bound=scalar.tail_bound,
        min_bin_width=scalar.min_bin_width, min_bin_height=scalar.min_bin_height,
        min_derivative=scalar.min_derivative, max_log_derivative=scalar.max_log_derivative,
        endpoint_derivatives=scalar.endpoint_derivatives,
    )
    inside = (inputs >= -scalar.tail_bound) & (inputs <= scalar.tail_bound)
    safe = torch.where(inside, inputs, torch.zeros_like(inputs))
    index = (safe.unsqueeze(-1) > cumx[..., 1:-1]).sum(-1, keepdim=True)
    x0 = cumx.gather(-1, index).squeeze(-1)
    y0 = cumy.gather(-1, index).squeeze(-1)
    width = widths.gather(-1, index).squeeze(-1)
    height = heights.gather(-1, index).squeeze(-1)
    d0 = derivatives.gather(-1, index).squeeze(-1)
    d1 = derivatives.gather(-1, index + 1).squeeze(-1)
    slope = height / width
    theta = (safe - x0) / width
    product = theta * (1.0 - theta)
    denominator = slope + (d0 + d1 - 2.0 * slope) * product
    numerator = height * (slope * theta.square() + d0 * product)
    values = torch.where(inside, y0 + numerator / denominator, inputs)
    if not compute_logdet:
        return values, torch.zeros_like(inputs)
    derivative = slope.square() * (
        d1 * theta.square() + 2.0 * slope * product + d0 * (1.0 - theta).square()
    ) / denominator.square()
    return values, torch.where(inside, derivative.log(), torch.zeros_like(inputs))
