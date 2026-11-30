"""Private first-order VJP for opted-in deterministic causal scalar inverses."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
from torch.autograd.function import FunctionCtx, once_differentiable

from dp_modified.backbones.scalar_maps import MonotoneScalarMap

Tensor = torch.Tensor


@dataclass(frozen=True)
class CausalInverseCore:
    """Unregistered callbacks for one private deterministic head.

    ``inverse(z,t,c,h,ell)`` retains the original sequential arithmetic and
    returns ``(u,ell_out)``. ``raw_parameters(u,t,c)`` predicts all scalar rates.
    Coordinates are floating ``(B,D)``, times ``(B,)``, conditions ``(B,Dc)``,
    step ``()`` and cumulative log determinants ``(B,)`` on one dtype/device.
    """

    inverse: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]
    raw_parameters: Callable[[Tensor, Tensor, Tensor], Tensor]
    scalar_map: MonotoneScalarMap


class _InverseContext(FunctionCtx):
    """Typed private autograd context; no module state is registered."""

    core: CausalInverseCore
    replay: bool
    replay_rows: Tensor | None
    saved_tensors: tuple[Tensor, ...]


def _vjp(
    outputs: tuple[Tensor, ...], inputs: tuple[Tensor, ...], cotangents: tuple[Tensor, ...],
    *, retain_graph: bool = False,
) -> tuple[Tensor | None, ...]:
    """Differentiate only graph-connected outputs, allowing unused inputs.

    Args:
        outputs: Floating output tensors, possibly constant (identity tails).
        inputs: Floating tensors requiring gradients.
        cotangents: Matching output-shaped upstream tensors.
        retain_graph: Whether subsequent VJPs reuse the same graph.

    Returns:
        One gradient or ``None`` per input; constant outputs contribute nothing.
    """

    active = [(value, grad) for value, grad in zip(outputs, cotangents, strict=True) if value.requires_grad]
    if not active:
        return (None,) * len(inputs)
    values, grads = zip(*active, strict=True)
    return tuple(torch.autograd.grad(values, inputs, grads, allow_unused=True, retain_graph=retain_graph))


class _CausalInverse(torch.autograd.Function):
    """Original numeric inverse with capability-owned row or whole-core replay."""

    @staticmethod
    def forward(
        ctx: _InverseContext, core: CausalInverseCore,
        z: Tensor, time: Tensor, condition: Tensor, step: Tensor, incoming: Tensor,
        *parameters: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run the shared sequential inverse without retaining its large graph.

        Args:
            ctx: Private autograd context.
            core: Deterministic callbacks and supported scalar map.
            z: Floating inverse coordinates ``(B,D)``.
            time: Matching floating times ``(B,)``.
            condition: Matching floating conditions ``(B,Dc)``.
            step: Matching floating scalar step ``()``.
            incoming: Matching cumulative inverse log determinant ``(B,)``.
            parameters: Explicit, unfrozen conditioner parameter tensors.

        Returns:
            Original recovered coordinates ``(B,D)`` and cumulative inverse
            log determinant ``(B,)`` without changing scalar addition order.
        """

        recovered, log_det = core.inverse(z, time, condition, step, incoming)
        ctx.core = core
        raw = core.raw_parameters(recovered, time, condition)
        ctx.replay_rows = core.scalar_map.inverse_replay_rows(z, recovered, raw, step)
        if ctx.replay_rows is not None:
            ctx.replay = bool(ctx.replay_rows.any().item())
            if ctx.replay and not bool(ctx.replay_rows.all().item()):
                ctx.save_for_backward(z, recovered, time, condition, step, incoming, *parameters)
                return recovered, log_det
        else:
            ctx.replay = core.scalar_map.inverse_requires_replay(z, recovered, raw, step)
        if ctx.replay:
            ctx.save_for_backward(z, time, condition, step, incoming, *parameters)
        else:
            ctx.save_for_backward(recovered, time, condition, step, *parameters)
        return recovered, log_det

    @staticmethod
    @once_differentiable
    def backward(ctx: _InverseContext, g: Tensor, beta: Tensor) -> tuple[Tensor | None, ...]:
        """Return the first-order dual-output VJP; double backward is unsupported.

        Args:
            ctx: Saved core, replay decision, inputs and explicit parameters.
            g: Coordinate cotangent ``(B,D)``.
            beta: Cumulative inverse-logdet cotangent ``(B,)``.

        Returns:
            Gradients for all explicit inputs in forward order, including
            condition/time/step and the unchanged incoming-logdet cotangent.
            The non-tensor core has no gradient.
        """

        with torch.enable_grad():
            if ctx.replay_rows is not None and ctx.replay and not bool(ctx.replay_rows.all().item()):
                z0, u0, t0, c0, h0, ell0, *parameters = ctx.saved_tensors
                return (None, *_partitioned_vjp(
                    ctx.core, z0, u0, t0, c0, h0, ell0, tuple(parameters), ctx.replay_rows, g, beta,
                ))
            if ctx.replay:
                z0, t0, c0, h0, ell0, *parameters = ctx.saved_tensors
                return (None, *_replay_vjp(ctx.core, z0, t0, c0, h0, ell0, tuple(parameters), g, beta))

            u0, t0, c0, h0, *parameters = ctx.saved_tensors
            return (None, *_implicit_vjp(ctx.core, u0, t0, c0, h0, tuple(parameters), g, beta))


def _replay_vjp(
    core: CausalInverseCore, z0: Tensor, t0: Tensor, c0: Tensor, h0: Tensor,
    ell0: Tensor, parameters: tuple[Tensor, ...], g: Tensor, beta: Tensor,
) -> tuple[Tensor | None, ...]:
    """Replay one complete row group through the unchanged inverse arithmetic.

    Args:
        core: Deterministic causal callbacks.
        z0: Floating coordinates ``(N,D)``.
        t0: Matching times ``(N,)``.
        c0: Matching conditions ``(N,Dc)``.
        h0: Matching scalar step.
        ell0: Incoming cumulative log determinants ``(N,)``.
        parameters: Explicit trainable shared parameters.
        g: Original coordinate cotangents ``(N,D)``, without rescaling.
        beta: Original logdet cotangents ``(N,)``, without rescaling.

    Returns:
        Input and parameter gradients in original order, preserving unused None.
    """
    z, time, condition, step, incoming = (
        value.detach().requires_grad_(True) for value in (z0, t0, c0, h0, ell0)
    )
    recovered, log_det = core.inverse(z, time, condition, step, incoming)
    return _vjp((recovered, log_det), (z, time, condition, step, incoming, *parameters), (g, beta))


def _implicit_vjp(
    core: CausalInverseCore, u0: Tensor, t0: Tensor, c0: Tensor, h0: Tensor,
    parameters: tuple[Tensor, ...], g: Tensor, beta: Tensor,
) -> tuple[Tensor | None, ...]:
    """Evaluate the shared first-order IFT at saved full-forward recovered rows.

    Args:
        core: Deterministic causal callbacks and scalar map.
        u0: Saved recovered coordinates ``(N,D)``; never replaced by subbatch inverse.
        t0: Matching times ``(N,)``.
        c0: Matching conditions ``(N,Dc)``.
        h0: Matching scalar step.
        parameters: Explicit trainable shared parameters.
        g: Unrescaled coordinate cotangents ``(N,D)``.
        beta: Unrescaled logdet cotangents ``(N,)``.

    Returns:
        Gradients in z/time/condition/step/incoming/parameters order.
    """
    u, time, condition, step = (value.detach().requires_grad_(True) for value in (u0, t0, c0, h0))
    mapped = core.scalar_map.forward_step(u, core.raw_parameters(u, time, condition), step)
    negative_log_det = -mapped.log_derivative.sum(1)
    q_u = _vjp((negative_log_det,), (u,), (beta,), retain_graph=True)[0]
    rhs = g if q_u is None else g + q_u
    rows = [torch.autograd.grad(mapped.values[:, index].sum(), u, retain_graph=True)[0]
            for index in range(u.shape[1])]
    jacobian = torch.stack(rows, 1)
    adjoint = torch.linalg.solve_triangular(jacobian.transpose(-1, -2), rhs.unsqueeze(-1), upper=True).squeeze(-1)
    derivatives = _vjp((mapped.values, negative_log_det), (time, condition, step, *parameters), (-adjoint, beta))
    return (adjoint, *derivatives[:3], beta, *derivatives[3:])


def _partitioned_vjp(
    core: CausalInverseCore, z: Tensor, recovered: Tensor, time: Tensor, condition: Tensor,
    step: Tensor, incoming: Tensor, parameters: tuple[Tensor, ...], replay_rows: Tensor,
    g: Tensor, beta: Tensor,
) -> tuple[Tensor | None, ...]:
    """Combine safe IFT and hazardous-row AD without changing cotangent scaling.

    Args:
        core: Row-independent causal head callbacks with a row-mask capability.
        z: Original full-forward inputs ``(B,D)``.
        recovered: Original full-forward inverse results ``(B,D)``.
        time: Matching times ``(B,)``.
        condition: Matching conditions ``(B,Dc)``.
        step: Shared scalar local step.
        incoming: Matching cumulative logdet ``(B,)``.
        parameters: Explicit shared trainable parameter tensors.
        replay_rows: Boolean hazardous-row mask ``(B,)`` on the input device.
        g: Original global-objective coordinate cotangents ``(B,D)``.
        beta: Original global-objective logdet cotangents ``(B,)``.

    Returns:
        Row input gradients scattered to original order, summed scalar/parameter
        gradients, and None only for inputs unused by both groups. New subbatch
        hazards conservatively replay the entire safe group, without recursion.
    """
    references = (z, time, condition, step, incoming, *parameters)
    combined: list[Tensor | None] = [None] * len(references)
    for mask, replay in ((~replay_rows, False), (replay_rows, True)):
        indices = mask.nonzero(as_tuple=True)[0]
        local_z, local_u, local_t, local_c, local_ell = (
            value[indices] for value in (z, recovered, time, condition, incoming)
        )
        if not replay:
            with torch.no_grad():
                # Re-evaluate batch-sensitive conditioner arithmetic at both the
                # saved IFT point and a subbatch inverse; neither replaces local_u.
                rebuilt, _ = core.inverse(local_z, local_t, local_c, step, local_ell)
                for point in (local_u, rebuilt):
                    hazards = core.scalar_map.inverse_replay_rows(
                        local_z, point, core.raw_parameters(point, local_t, local_c), step,
                    )
                    if hazards is None:
                        raise RuntimeError("Row replay capability disappeared during backward.")
                    replay = replay or bool(hazards.any().item())
        derivatives = (
            _replay_vjp(core, local_z, local_t, local_c, step, local_ell, parameters, g[indices], beta[indices])
            if replay else _implicit_vjp(core, local_u, local_t, local_c, step, parameters, g[indices], beta[indices])
        )
        for index, derivative in enumerate(derivatives):
            if derivative is None:
                continue
            previous = combined[index]
            if index in (0, 1, 2, 4):
                if previous is None:
                    previous = torch.zeros_like(references[index])
                previous[indices] = derivative
                combined[index] = previous
            else:
                combined[index] = derivative if previous is None else previous + derivative
    return tuple(combined)


def implicit_causal_inverse(
    core: CausalInverseCore, z: Tensor, time: Tensor, condition: Tensor,
    step: Tensor, incoming: Tensor, parameters: tuple[Tensor, ...],
) -> tuple[Tensor, Tensor]:
    """Apply the private scalar-capability first-order inverse autograd boundary.

    Args:
        core: Deterministic strict-causal callbacks; rotations stay outside.
        z: Floating ``(B,D)`` coordinates (float32 or float64).
        time: Matching floating times ``(B,)``.
        condition: Matching floating conditions ``(B,Dc)``.
        step: Matching floating rank-zero nonzero step.
        incoming: Matching floating cumulative log determinant ``(B,)``.
        parameters: All trainable conditioner parameters, explicitly supplied
            so ordinary autograd accumulation and freezing remain effective.

    Returns:
        Original numeric inverse ``(B,D)`` and cumulative log determinant
        ``(B,)``. Unit-RQS hazards replay whole rows, with conservative subbatch
        rechecks; learned-RQS keeps whole-core replay. Validated smooth centered
        shifts use the same implicit VJP without inverse AD replay.
    """

    return cast(tuple[Tensor, Tensor], _CausalInverse.apply(core, z, time, condition, step, incoming, *parameters))
