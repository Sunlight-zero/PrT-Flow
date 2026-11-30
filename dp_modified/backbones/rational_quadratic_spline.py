"""Monotone rational-quadratic spline utilities for scalar action maps."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

EndpointDerivatives = Literal["learned", "unit"]


def _inverse_softplus(value: float) -> float:
    """Return the scalar inverse of softplus for a positive input."""

    return math.log(math.expm1(value))


def _constrained_parameters(
    raw: torch.Tensor,
    *,
    bins: int,
    tail_bound: float,
    min_bin_width: float,
    min_bin_height: float,
    min_derivative: float,
    max_log_derivative: float,
    endpoint_derivatives: EndpointDerivatives = "learned",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Constrain raw logits/rates to positive spline parameters.

    Args:
        raw: Floating ``(*S,3K+1)`` learned or ``(*S,3K-1)`` unit parameters.
        bins: Number K of bins.
        tail_bound: Positive interval half-width.
        min_bin_width: Positive bin-width floor.
        min_bin_height: Positive bin-height floor.
        min_derivative: Positive interior knot-derivative floor.
        max_log_derivative: Symmetric learned log-derivative bound.
        endpoint_derivatives: Learned endpoints or constant unit endpoints.

    Returns:
        Widths/heights ``(*S,K)`` and derivatives ``(*S,K+1)``. Unit endpoint
        derivatives are exactly one and consume no raw output channels.
    """

    raw_widths = raw[..., :bins]
    raw_heights = raw[..., bins : 2 * bins]
    raw_derivatives = raw[..., 2 * bins :]
    width_total = 2.0 * tail_bound - bins * min_bin_width
    height_total = 2.0 * tail_bound - bins * min_bin_height
    widths = F.softmax(raw_widths, dim=-1) * width_total + min_bin_width
    heights = F.softmax(raw_heights, dim=-1) * height_total + min_bin_height
    derivatives = min_derivative + F.softplus(
        raw_derivatives + _inverse_softplus(1.0 - min_derivative)
    )
    log_derivatives = derivatives.log().clamp(-max_log_derivative, max_log_derivative)
    derivatives = log_derivatives.exp()
    if endpoint_derivatives == "unit":
        derivatives = F.pad(derivatives, (1, 1), value=1.0)
    return widths, heights, derivatives


def _spline_geometry(
    raw: torch.Tensor, *, bins: int, tail_bound: float, min_bin_width: float,
    min_bin_height: float, min_derivative: float, max_log_derivative: float,
    endpoint_derivatives: EndpointDerivatives,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the same constrained geometry for evaluation and replay detection.

    Args:
        raw: Floating ``(*S,3K+1)`` learned or ``(*S,3K-1)`` unit parameters.
        bins: Number K of rational-quadratic bins.
        tail_bound: Positive interval half-width B.
        min_bin_width: Positive width floor before cumulative differences.
        min_bin_height: Positive height floor before cumulative differences.
        min_derivative: Positive interior derivative floor.
        max_log_derivative: Symmetric interior log-derivative bound.
        endpoint_derivatives: Learned slopes or two constant unit slopes.

    Returns:
        Widths/heights ``(*S,K)``, derivatives and cumulative x/y boundaries
        ``(*S,K+1)``. Unit mode pins endpoints and checks finite positive
        geometry; learned mode retains the historical arithmetic.
    """
    widths, heights, derivatives = _constrained_parameters(
        raw, bins=bins, tail_bound=tail_bound, min_bin_width=min_bin_width,
        min_bin_height=min_bin_height, min_derivative=min_derivative,
        max_log_derivative=max_log_derivative, endpoint_derivatives=endpoint_derivatives,
    )
    cumx = F.pad(_deterministic_cumulative_sum(widths), (1, 0)) - tail_bound
    cumy = F.pad(_deterministic_cumulative_sum(heights), (1, 0)) - tail_bound
    if endpoint_derivatives == "unit":
        cumx = torch.cat((torch.full_like(cumx[..., :1], -tail_bound), cumx[..., 1:-1],
                          torch.full_like(cumx[..., :1], tail_bound)), -1)
        cumy = torch.cat((torch.full_like(cumy[..., :1], -tail_bound), cumy[..., 1:-1],
                          torch.full_like(cumy[..., :1], tail_bound)), -1)
        widths, heights = cumx[..., 1:] - cumx[..., :-1], cumy[..., 1:] - cumy[..., :-1]
        if any(not bool((torch.isfinite(v) & (v > 0)).all()) for v in (widths, heights, derivatives)):
            raise ValueError("unit RQS requires finite positive bin sizes and derivatives.")
    return widths, heights, derivatives, cumx, cumy


def _unit_inverse_root(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Solve admitted unit-RQS roots without clamping or surrogate gradients.

    Args:
        a: Finite quadratic coefficient tensor ``(N,)``, FP32 or FP64.
        b: Matching linear coefficients.
        c: Matching constant coefficients.

    Returns:
        Unmodified analytic roots ``(N,)`` within ``[-8*eps,1+8*eps]``.
        Rejects nonfinite coefficients/discriminants, nonpositive discriminants,
        cancellation-degenerate denominators and roots outside that tolerance.
        The tolerance admits rounding, not extrapolation or a clipped map.
    """
    discriminant = b.square() - 4.0 * a * c
    if not bool((torch.isfinite(a) & torch.isfinite(b) & torch.isfinite(c)
                 & torch.isfinite(discriminant) & (discriminant > 0)).all()):
        raise ValueError("unit RQS inverse has invalid coefficients or discriminant.")
    root = discriminant.sqrt()
    denominator = -b - root
    eps = torch.finfo(a.dtype).eps
    scale = b.abs() + root
    if not bool((torch.isfinite(denominator) & (denominator.abs() > 8 * eps * scale)).all()):
        raise ValueError("unit RQS inverse denominator is numerically degenerate.")
    theta = 2.0 * c / denominator
    if not bool((torch.isfinite(theta) & (theta >= -8 * eps) & (theta <= 1 + 8 * eps)).all()):
        raise ValueError("unit RQS inverse root exceeds 8*dtype-epsilon domain tolerance.")
    return theta


def _deterministic_cumulative_sum(values: torch.Tensor) -> torch.Tensor:
    """Return the last-axis cumulative sum without CUDA's nondeterministic kernel."""

    width = values.shape[-1]
    upper_triangle = torch.ones(
        (width, width),
        device=values.device,
        dtype=values.dtype,
    ).triu()
    cumulative: torch.Tensor = values @ upper_triangle
    return cumulative


def rational_quadratic_spline(
    inputs: torch.Tensor,
    raw: torch.Tensor,
    *,
    inverse: bool,
    bins: int = 16,
    tail_bound: float = 8.0,
    min_bin_width: float = 1.0e-3,
    min_bin_height: float = 1.0e-3,
    min_derivative: float = 1.0e-3,
    max_log_derivative: float = 3.0,
    endpoint_derivatives: EndpointDerivatives = "learned",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply an elementwise monotone RQS with identity tails.

    Args:
        inputs: Floating values with arbitrary shape ``S``.
        raw: Unconstrained parameters ``(*S,3*bins+1)`` in learned mode,
            ``(*S,3*bins-1)`` in unit mode, matching inputs' dtype/device.
        inverse: Apply the analytic inverse when true.
        bins: Number of spline bins inside the bounded interval.
        tail_bound: Half-width of the spline interval; values outside it pass
            through unchanged.
        min_bin_width: Strict lower bound for every bin width.
        min_bin_height: Strict lower bound for every bin height.
        min_derivative: Strict positive lower bound for knot derivatives.
        max_log_derivative: Symmetric bound on knot log derivatives.
        endpoint_derivatives: ``learned`` keeps historical ``3K+1`` raw/state
            and clamped inverse. ``unit`` uses ``3K-1`` raw, fixed endpoint
            slopes, pinned geometry and admitted unclamped roots; FP32/64
            without autocast only. Its map is C1, not generally C2.

    Returns:
        Transformed values and elementwise ``log|derivative|``, both shaped
        exactly like ``inputs``. Zero raw parameters represent identity.
    """

    if not isinstance(bins, int) or isinstance(bins, bool) or bins <= 1:
        raise ValueError(f"bins must be an integer greater than one, got {bins!r}.")
    if endpoint_derivatives not in ("learned", "unit"):
        raise ValueError("endpoint_derivatives must be learned or unit.")
    parameter_dim = 3 * bins + (1 if endpoint_derivatives == "learned" else -1)
    if raw.shape != (*inputs.shape, parameter_dim):
        raise ValueError(
            f"raw must have shape {(*inputs.shape, parameter_dim)}, got {tuple(raw.shape)}."
        )
    if not math.isfinite(tail_bound) or tail_bound <= 0.0:
        raise ValueError(f"tail_bound must be positive and finite, got {tail_bound!r}.")
    if not 0.0 < min_bin_width * bins < 2.0 * tail_bound:
        raise ValueError("min_bin_width is incompatible with tail_bound and bins.")
    if not 0.0 < min_bin_height * bins < 2.0 * tail_bound:
        raise ValueError("min_bin_height is incompatible with tail_bound and bins.")
    if not 0.0 < min_derivative < 1.0:
        raise ValueError("min_derivative must lie in (0,1).")
    if not math.isfinite(max_log_derivative) or max_log_derivative <= 0.0:
        raise ValueError("max_log_derivative must be positive and finite.")

    if endpoint_derivatives == "unit":
        if inputs.dtype not in (torch.float32, torch.float64) or raw.dtype != inputs.dtype:
            raise ValueError("unit RQS requires matching FP32/64 inputs and parameters.")
        if torch.is_autocast_enabled(inputs.device.type):
            raise ValueError("unit RQS requires autocast disabled.")
        if not bool(torch.isfinite(inputs).all() & torch.isfinite(raw).all()):
            raise ValueError("unit RQS requires finite inputs and parameters.")
    widths, heights, derivatives, cumulative_widths, cumulative_heights = _spline_geometry(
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
    outputs = inputs.clone()
    logabsdet = torch.zeros_like(inputs)
    if not bool(inside.any()):
        return outputs, logabsdet

    flat_inside = inside.reshape(-1)
    flat_inputs = inputs.reshape(-1)[flat_inside]
    flat_widths = widths.reshape(-1, bins)[flat_inside]
    flat_heights = heights.reshape(-1, bins)[flat_inside]
    flat_cumulative_widths = cumulative_widths.reshape(-1, bins + 1)[flat_inside]
    flat_cumulative_heights = cumulative_heights.reshape(-1, bins + 1)[flat_inside]
    flat_derivatives = derivatives.reshape(-1, bins + 1)[flat_inside]
    boundaries = flat_cumulative_heights if inverse else flat_cumulative_widths
    index = torch.searchsorted(
        boundaries[:, 1:-1].contiguous(), flat_inputs.detach().unsqueeze(-1), right=False
    ).squeeze(-1)
    row = torch.arange(index.numel(), device=index.device)
    x0 = flat_cumulative_widths[row, index]
    y0 = flat_cumulative_heights[row, index]
    width = flat_widths[row, index]
    height = flat_heights[row, index]
    slope = height / width
    d0 = flat_derivatives[row, index]
    d1 = flat_derivatives[row, index + 1]

    if inverse:
        value = flat_inputs - y0
        common = d0 + d1 - 2.0 * slope
        a = value * common + height * (slope - d0)
        b = height * d0 - value * common
        c = -slope * value
        if endpoint_derivatives == "unit":
            theta = _unit_inverse_root(a, b, c)
        else:
            discriminant = (b.square() - 4.0 * a * c).clamp_min(0.0)
            denominator = -b - discriminant.sqrt()
            safe_linear_b = torch.where(b.abs() > 1.0e-12, b, torch.ones_like(b))
            theta = torch.where(denominator.abs() > 1.0e-12, 2.0 * c / denominator, -c / safe_linear_b)
            theta = theta.clamp(0.0, 1.0)
        selected_outputs = x0 + theta * width
    else:
        theta = (flat_inputs - x0) / width

    theta_one_minus = theta * (1.0 - theta)
    denominator_rqs = slope + (d0 + d1 - 2.0 * slope) * theta_one_minus
    derivative_numerator = slope.square() * (
        d1 * theta.square() + 2.0 * slope * theta_one_minus + d0 * (1.0 - theta).square()
    )
    if not inverse:
        numerator = height * (slope * theta.square() + d0 * theta_one_minus)
        selected_outputs = y0 + numerator / denominator_rqs
    derivative = derivative_numerator / denominator_rqs.square()
    if endpoint_derivatives == "unit" and not bool((torch.isfinite(derivative) & (derivative > 0)
                                                   & torch.isfinite(selected_outputs)).all()):
        raise ValueError("unit RQS produced a nonfinite value or nonpositive derivative.")
    selected_logabsdet = derivative.log()
    if inverse:
        selected_logabsdet = -selected_logabsdet

    flat_outputs = outputs.reshape(-1)
    flat_logabsdet = logabsdet.reshape(-1)
    flat_outputs[flat_inside] = selected_outputs
    flat_logabsdet[flat_inside] = selected_logabsdet
    return outputs, logabsdet


def rqs_inverse_replay_mask(
    inputs: torch.Tensor,
    recovered: torch.Tensor,
    raw: torch.Tensor,
    *,
    bins: int,
    tail_bound: float,
    min_bin_width: float,
    min_bin_height: float,
    min_derivative: float,
    max_log_derivative: float,
    endpoint_derivatives: EndpointDerivatives = "learned",
) -> torch.Tensor:
    """Detect known inverse branch neighborhoods requiring ordinary AD.

    Args:
        inputs: Floating inverse inputs shaped ``(B,D)``.
        recovered: Recovered coordinates with the same shape/dtype/device.
        raw: Scaled parameters ``(B,D,3*bins+1)`` learned or
            ``(B,D,3*bins-1)`` unit, matching inputs' dtype/device.
        bins: Number of spline bins.
        tail_bound: Positive identity-tail boundary magnitude.
        min_bin_width: Lower bound for bin widths.
        min_bin_height: Lower bound for bin heights.
        min_derivative: Lower bound for knot derivatives.
        max_log_derivative: Symmetric knot log-derivative bound.
        endpoint_derivatives: Actual kernel endpoint mode and raw width.

    Returns:
        Boolean mask ``(B,D)`` on the input device: coordinates near a tail/knot, changing their inside mask,
        or reaches an inverse root protection branch. This conservative test
        covers known fixtures, not every possible ill-conditioned inverse.
        Call under no-grad with parameters reconstructed from recovered inputs.
    """

    widths, heights, derivatives, cumx, cumy = _spline_geometry(
        raw, bins=bins, tail_bound=tail_bound, min_bin_width=min_bin_width,
        min_bin_height=min_bin_height, min_derivative=min_derivative,
        max_log_derivative=max_log_derivative,
        endpoint_derivatives=endpoint_derivatives,
    )
    tail = ((inputs.abs() - tail_bound).abs() <= 1e-5) | ((recovered.abs() - tail_bound).abs() <= 1e-5)
    eps = torch.finfo(inputs.dtype).eps
    knot_y = ((inputs.unsqueeze(-1) - cumy[..., 1:-1]).abs()
              <= 8 * eps * cumy[..., 1:-1].abs().clamp_min(1)).any(-1)
    knot_x = ((recovered.unsqueeze(-1) - cumx[..., 1:-1]).abs()
              <= 8 * eps * cumx[..., 1:-1].abs().clamp_min(1)).any(-1)
    inside = inputs.abs() <= tail_bound
    branch = inside != (recovered.abs() <= tail_bound)
    flat_inputs = inputs.reshape(-1)
    flat_y = cumy.reshape(-1, bins + 1)
    index = torch.searchsorted(
        flat_y[:, 1:-1].contiguous(), flat_inputs[:, None], right=False,
    ).squeeze(-1)
    row = torch.arange(index.numel(), device=inputs.device)
    width = widths.reshape(-1, bins)[row, index]
    height = heights.reshape(-1, bins)[row, index]
    slope = height / width
    d = derivatives.reshape(-1, bins + 1)
    d0, d1 = d[row, index], d[row, index + 1]
    value = flat_inputs - flat_y[row, index]
    common = d0 + d1 - 2 * slope
    a = value * common + height * (slope - d0)
    b = height * d0 - value * common
    c = -slope * value
    if endpoint_derivatives == "unit":
        # The actual admitted unit kernel has no root-clamp branch. Validate
        # only inside coordinates; tails never solve this quadratic.
        _unit_inverse_root(a[inside.reshape(-1)], b[inside.reshape(-1)], c[inside.reshape(-1)])
        guard = torch.zeros_like(inside)
    else:
        discriminant = b.square() - 4 * a * c
        denominator = -b - discriminant.clamp_min(0).sqrt()
        safe_b = torch.where(b.abs() > 1e-12, b, torch.ones_like(b))
        theta = torch.where(denominator.abs() > 1e-12, 2 * c / denominator, -c / safe_b)
        guard = ((discriminant <= 0) | (denominator.abs() <= 1e-10)
                 | (theta < 0) | (theta > 1) | ~torch.isfinite(theta)).reshape_as(inputs) & inside
    return tail | knot_x | knot_y | branch | guard


def rqs_inverse_requires_replay(
    inputs: torch.Tensor, recovered: torch.Tensor, raw: torch.Tensor, *,
    bins: int, tail_bound: float, min_bin_width: float, min_bin_height: float,
    min_derivative: float, max_log_derivative: float,
    endpoint_derivatives: EndpointDerivatives = "learned",
) -> bool:
    """Reduce the shared coordinate guard to the original whole-core decision.

    Args:
        inputs: Floating inverse coordinates ``(B,D)``.
        recovered: Matching recovered coordinates.
        raw: Matching scaled rates ``(B,D,3K+1)`` learned or ``(B,D,3K-1)`` unit.
        bins: Number K of spline bins.
        tail_bound: Positive identity-tail boundary.
        min_bin_width: Positive minimum bin width.
        min_bin_height: Positive minimum bin height.
        min_derivative: Positive minimum knot derivative.
        max_log_derivative: Symmetric knot log-derivative bound.
        endpoint_derivatives: Actual kernel endpoint mode.

    Returns:
        True if any coordinate requires the conservative original AD path.
    """
    return bool(rqs_inverse_replay_mask(
        inputs, recovered, raw, bins=bins, tail_bound=tail_bound,
        min_bin_width=min_bin_width, min_bin_height=min_bin_height,
        min_derivative=min_derivative, max_log_derivative=max_log_derivative,
        endpoint_derivatives=endpoint_derivatives,
    ).any().item())


__all__ = ["rational_quadratic_spline"]
