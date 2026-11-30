"""Fixed-shape tensor kernels for the validated rational-quadratic spline.

These internal kernels intentionally do not validate tensor values or scalar
options. Public scalar-map entry points own those checks. Static spline
configuration controls Python branches; tensor values never control shapes,
Python branching, or host synchronization. Both kernels retain ordinary and
higher-order autograd, including differentiation through a scaled raw tensor.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from dp_modified.backbones.rational_quadratic_spline import (
    EndpointDerivatives,
    _constrained_parameters,
    _deterministic_cumulative_sum,
)


def rqs_geometry_tensor(
    raw: torch.Tensor,
    *,
    bins: int,
    tail_bound: float,
    min_bin_width: float,
    min_bin_height: float,
    min_derivative: float,
    max_log_derivative: float,
    endpoint_derivatives: EndpointDerivatives,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct spline geometry without data-dependent validation.

    Args:
        raw: Finite floating parameters of shape (*S,3*K+1) for learned
            endpoints or (*S,3*K-1) for unit endpoints. Unit mode requires
            FP32/64 and disabled autocast, checked by the caller.
        bins: Validated integer bin count K > 1.
        tail_bound: Validated finite positive interval half-width B.
        min_bin_width: Positive width floor with K*floor < 2*B.
        min_bin_height: Positive height floor with K*floor < 2*B.
        min_derivative: Knot derivative floor strictly between zero and one.
        max_log_derivative: Finite positive symmetric log-slope limit.
        endpoint_derivatives: Static learned or constant-unit endpoint mode.

    Returns:
        Widths/heights (*S,K), derivatives (*S,K+1), and cumulative x/y
        boundaries (*S,K+1), in the raw tensor's dtype/device. This uses the
        existing parameterization and cumulative arithmetic. Unit endpoints
        are pinned before bin sizes are recomputed; callers must enforce the
        existing finite-positive geometry contract.
    """
    widths, heights, derivatives = _constrained_parameters(
        raw,
        bins=bins,
        tail_bound=tail_bound,
        min_bin_width=min_bin_width,
        min_bin_height=min_bin_height,
        min_derivative=min_derivative,
        max_log_derivative=max_log_derivative,
        endpoint_derivatives=endpoint_derivatives,
    )
    cumulative_widths = F.pad(_deterministic_cumulative_sum(widths), (1, 0)) - tail_bound
    cumulative_heights = F.pad(_deterministic_cumulative_sum(heights), (1, 0)) - tail_bound
    if endpoint_derivatives == "unit":
        cumulative_widths = torch.cat((
            torch.full_like(cumulative_widths[..., :1], -tail_bound),
            cumulative_widths[..., 1:-1],
            torch.full_like(cumulative_widths[..., :1], tail_bound),
        ), dim=-1)
        cumulative_heights = torch.cat((
            torch.full_like(cumulative_heights[..., :1], -tail_bound),
            cumulative_heights[..., 1:-1],
            torch.full_like(cumulative_heights[..., :1], tail_bound),
        ), dim=-1)
        widths = cumulative_widths[..., 1:] - cumulative_widths[..., :-1]
        heights = cumulative_heights[..., 1:] - cumulative_heights[..., :-1]
    return widths, heights, derivatives, cumulative_widths, cumulative_heights


def _rqs_forward_tensor(
    inputs: torch.Tensor,
    raw: torch.Tensor,
    *,
    bins: int = 16,
    tail_bound: float = 8.0,
    min_bin_width: float = 1.0e-3,
    min_bin_height: float = 1.0e-3,
    min_derivative: float = 1.0e-3,
    max_log_derivative: float = 3.0,
    endpoint_derivatives: EndpointDerivatives = "learned",
    collect_validity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a prevalidated forward spline using only fixed-shape tensors.

    Args:
        inputs: Finite floating scalar coordinates of arbitrary shape S.
        raw: Finite floating parameters (*S,3*K+1) for learned endpoints
            or (*S,3*K-1) for unit endpoints, matching inputs' dtype/device.
            For rate-RQS, pass h * bounded_rates without detaching it.
        bins: Validated integer K > 1.
        tail_bound: Validated positive half-width B of the spline domain.
        min_bin_width: Positive width floor with K*floor < 2*B.
        min_bin_height: Positive height floor with K*floor < 2*B.
        min_derivative: Knot derivative floor strictly between zero and one.
        max_log_derivative: Finite positive symmetric knot log-slope bound.
        endpoint_derivatives: Static learned or constant-unit endpoint mode.
            Unit mode is admitted only in FP32/64 with autocast disabled.
        collect_validity: Static flag collecting the original numerical
            output and unit-geometry predicates as one scalar bool tensor.

    Returns:
        Transformed values and elementwise forward log absolute derivatives,
        both shaped S and matching inputs' dtype/device, and one scalar bool
        validity tensor. Validity is constant true when not collected. Tails
        are exact identity with zero log derivative. The knot convention
        matches the reference's left-bin searchsorted(right=False).

    This is the same finite RQS transform as the checked implementation, not
    an ODE trace approximation. Callers retain input, configuration, unit
    geometry and output checks. No inverse-root or zero-step branch is added.
    """
    widths, heights, derivatives, cumulative_widths, cumulative_heights = rqs_geometry_tensor(
        raw,
        bins=bins,
        tail_bound=tail_bound,
        min_bin_width=min_bin_width,
        min_bin_height=min_bin_height,
        min_derivative=min_derivative,
        max_log_derivative=max_log_derivative,
        endpoint_derivatives=endpoint_derivatives,
    )
    inside = (inputs >= -tail_bound) & (inputs <= tail_bound)
    # A harmless in-domain value keeps unused tail polynomial calculations
    # finite, including their gradients, before the final identity selection.
    safe_inputs = torch.where(inside, inputs, torch.zeros_like(inputs))
    index = torch.searchsorted(
        cumulative_widths[..., 1:-1].contiguous(),
        safe_inputs.detach().unsqueeze(-1).contiguous(),
        right=False,
    )
    x0 = cumulative_widths.gather(-1, index).squeeze(-1)
    y0 = cumulative_heights.gather(-1, index).squeeze(-1)
    width = widths.gather(-1, index).squeeze(-1)
    height = heights.gather(-1, index).squeeze(-1)
    d0 = derivatives.gather(-1, index).squeeze(-1)
    d1 = derivatives.gather(-1, index + 1).squeeze(-1)
    slope = height / width
    theta = (safe_inputs - x0) / width
    theta_one_minus = theta * (1.0 - theta)
    denominator = slope + (d0 + d1 - 2.0 * slope) * theta_one_minus
    numerator = height * (slope * theta.square() + d0 * theta_one_minus)
    mapped = y0 + numerator / denominator
    derivative_numerator = slope.square() * (
        d1 * theta.square() + 2.0 * slope * theta_one_minus + d0 * (1.0 - theta).square()
    )
    derivative = derivative_numerator / denominator.square()
    log_derivative = derivative.log()
    outputs = torch.where(inside, mapped, inputs)
    log_derivative = torch.where(inside, log_derivative, torch.zeros_like(inputs))
    valid = torch.ones((), dtype=torch.bool, device=inputs.device)
    if collect_validity:
        valid = torch.isfinite(outputs).all() & torch.isfinite(log_derivative).all()
        if endpoint_derivatives == "unit":
            valid = (
                valid
                & (torch.isfinite(widths) & (widths > 0)).all()
                & (torch.isfinite(heights) & (heights > 0)).all()
                & (torch.isfinite(derivatives) & (derivatives > 0)).all()
                & ((~inside) | (torch.isfinite(derivative) & (derivative > 0))).all()
            )
    return outputs, log_derivative, valid


def rqs_forward_tensor(
    inputs: torch.Tensor,
    raw: torch.Tensor,
    *,
    bins: int = 16,
    tail_bound: float = 8.0,
    min_bin_width: float = 1.0e-3,
    min_bin_height: float = 1.0e-3,
    min_derivative: float = 1.0e-3,
    max_log_derivative: float = 3.0,
    endpoint_derivatives: EndpointDerivatives = "learned",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the fixed-shape forward RQS values and log derivatives.

    Args:
        inputs: Prevalidated finite floating coordinates of arbitrary shape S.
        raw: Matching floating parameters (*S,3*K+1) for learned endpoints or
            (*S,3*K-1) for unit endpoints, with the same dtype/device.
        bins: Validated integer bin count K > 1.
        tail_bound: Positive domain half-width B.
        min_bin_width: Positive width floor with K*floor < 2*B.
        min_bin_height: Positive height floor with K*floor < 2*B.
        min_derivative: Positive knot slope floor less than one.
        max_log_derivative: Positive symmetric log-slope bound.
        endpoint_derivatives: Static endpoint mode. Unit requires FP32/64
            without autocast and finite-positive geometry, checked externally.

    Returns:
        Values and forward log absolute derivatives, both matching S and
        inputs' dtype/device. No numerical predicates are evaluated here.
        Tails are identity. Tensor-only execution retains higher derivatives.
    """
    values, log_derivative, _ = _rqs_forward_tensor(
        inputs, raw, bins=bins, tail_bound=tail_bound,
        min_bin_width=min_bin_width, min_bin_height=min_bin_height,
        min_derivative=min_derivative, max_log_derivative=max_log_derivative,
        endpoint_derivatives=endpoint_derivatives,
    )
    return values, log_derivative


def rqs_forward_tensor_with_validity(
    inputs: torch.Tensor,
    raw: torch.Tensor,
    *,
    bins: int = 16,
    tail_bound: float = 8.0,
    min_bin_width: float = 1.0e-3,
    min_bin_height: float = 1.0e-3,
    min_derivative: float = 1.0e-3,
    max_log_derivative: float = 3.0,
    endpoint_derivatives: EndpointDerivatives = "learned",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return forward RQS tensors plus aggregate internal numerical validity.

    Args:
        inputs: Prevalidated finite floating coordinates of arbitrary shape S.
        raw: Matching finite floating parameters (*S,3*K+1) for learned or
            (*S,3*K-1) for unit endpoints, in the same dtype/device.
        bins: Validated integer K > 1.
        tail_bound: Validated finite positive half-width B.
        min_bin_width: Positive width floor with K*floor < 2*B.
        min_bin_height: Positive height floor with K*floor < 2*B.
        min_derivative: Knot slope floor strictly between zero and one.
        max_log_derivative: Finite positive symmetric log-slope bound.
        endpoint_derivatives: Static endpoint mode; unit requires FP32/64
            and autocast disabled, enforced by the surrounding public entry.

    Returns:
        Values/log derivatives of shape S, and a rank-zero bool on the same
        device. The bool includes finite outputs/log derivatives and, for
        unit mode, all finite-positive widths/heights/knot slopes plus the
        in-domain finite-positive output derivative. It does not replace
        caller-owned input, dtype/device, autocast, shape or option checks.
        Callers can combine flags and raise once at the public boundary.
    """
    return _rqs_forward_tensor(
        inputs, raw, bins=bins, tail_bound=tail_bound,
        min_bin_width=min_bin_width, min_bin_height=min_bin_height,
        min_derivative=min_derivative, max_log_derivative=max_log_derivative,
        endpoint_derivatives=endpoint_derivatives, collect_validity=True,
    )


__all__ = ["rqs_forward_tensor", "rqs_forward_tensor_with_validity", "rqs_geometry_tensor"]
