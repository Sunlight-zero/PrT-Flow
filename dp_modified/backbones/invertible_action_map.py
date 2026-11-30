"""Typed capability for deterministic local action maps."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, overload

import torch

from dp_modified.backbones.base import ActionBackbone
from dp_modified.core.types import Condition


@dataclass(frozen=True)
class InvertibleMapOutput:
    """Output of one local-map transformation.

    ``trajectory`` is the transformed action chunk with shape ``(B,Tp,Da)``.
    ``log_prob`` is the per-sample pre-squash density after applying this
    transformation, and ``log_det`` is the log absolute determinant of the
    Jacobian of the transformation actually applied. Both density tensors have
    shape ``(B,)`` and match the trajectory dtype and device.
    """

    trajectory: torch.Tensor
    log_prob: torch.Tensor
    log_det: torch.Tensor


@dataclass(frozen=True)
class _ValidatedInvertibleActionMapInputs:
    """Normalized values shared by local-map implementations."""

    time: torch.Tensor
    global_cond: torch.Tensor
    step_size: torch.Tensor | None
    log_prob: torch.Tensor | None


class TensorUniformChainExecutor(ABC):
    """Optional tensor-only chain capability, with numerical validity deferred.

    Implementations own network-specific preparation and may keep module
    references, but must not retain sampled tensors between calls. The pure
    core reports every intermediate numerical failure through a scalar bool.
    """

    @abstractmethod
    def prepare_inputs(
        self, trajectory: torch.Tensor, condition: Condition, *, step_count: int,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None:
        """Validate metadata and prepare fresh per-call auxiliary tensors.

        Args:
            trajectory: Floating initial actions ``(B,Tp,Da)``.
            condition: Batch-aligned public condition.
            step_count: Positive number of uniform steps.

        Returns:
            Condition tensor ``(B,Dc)`` and implementation-owned tensor tuple,
            all on the input device/dtype; None requests ordinary execution.
            Numerical input validation is deferred to ``forward_tensor``.
        """
        raise NotImplementedError

    @abstractmethod
    def forward_tensor(
        self, trajectory: torch.Tensor, global_cond: torch.Tensor,
        log_prob: torch.Tensor, step_count: int, auxiliary: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute the pure chain without host reads or data-dependent branches.

        Args:
            trajectory: Floating initial actions ``(B,Tp,Da)``.
            global_cond: Matching prepared condition ``(B,Dc)``.
            log_prob: Matching initial density ``(B,)``.
            step_count: Positive static uniform step count.
            auxiliary: Fresh tensors returned by ``prepare_inputs``.

        Returns:
            Final actions, density ``(B,)``, total forward logdet ``(B,)``
            and scalar bool validity, covering all intermediate numerics.
        """
        raise NotImplementedError


class InvertibleActionMapBackbone(ActionBackbone):
    """Action backbone exposing a generator and invertible forward local maps.

    The default call returns the analytic infinitesimal velocity. Callers that
    need a finite local transformation must opt in with ``take_step=True`` and
    provide an explicit ``step_size`` and cumulative ``log_prob``. In this
    repository, invertible means the macroscopic forward map is bijective and
    its forward Jacobian density is tractable; an implementation need not offer
    an explicit inverse map.
    """

    @overload
    def forward(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        extra_times: dict[str, torch.Tensor] | None = None,
        take_step: Literal[False] = False,
        step_size: None = None,
        log_prob: None = None,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        extra_times: dict[str, torch.Tensor] | None = None,
        take_step: Literal[True],
        step_size: float | torch.Tensor,
        log_prob: torch.Tensor,
    ) -> InvertibleMapOutput: ...

    def forward(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        extra_times: dict[str, torch.Tensor] | None = None,
        take_step: bool = False,
        step_size: float | torch.Tensor | None = None,
        log_prob: torch.Tensor | None = None,
    ) -> torch.Tensor | InvertibleMapOutput:
        """Return analytic velocity or one explicit local step.

        Args:
            trajectory: Floating action chunk with shape ``(B,Tp,Da)``.
            time: Floating scalar or ``(B,)`` tensor in ``[0,1]``. A scalar is
                expanded to the batch without changing dtype or device.
            condition: Condition containing a floating ``global_cond`` tensor.
            extra_times: Compatibility argument from :class:`ActionBackbone`;
                local-map implementations do not read a step size from it.
            take_step: Select the finite-step branch when true.
            step_size: Python float or rank-zero tensor in ``[0,1]``. It is
                required only for the finite-step branch.
            log_prob: Per-sample cumulative pre-squash log probability with
                shape ``(B,)``. It is required only for the finite-step branch.

        Returns:
            A velocity tensor matching ``trajectory`` by default, or a
            :class:`InvertibleMapOutput` when ``take_step=True``.

        Raises:
            ValueError: If step-only arguments are supplied to the velocity
                branch or required finite-step arguments are missing.
        """

        del extra_times
        if not take_step:
            if step_size is not None:
                raise ValueError("step_size is only valid when take_step=True.")
            if log_prob is not None:
                raise ValueError("log_prob is only valid when take_step=True.")
            return self.velocity(trajectory, time, condition)
        if step_size is None:
            raise ValueError("take_step=True requires step_size.")
        if log_prob is None:
            raise ValueError("take_step=True requires log_prob.")
        _validate_invertible_action_map_inputs(
            trajectory,
            time,
            condition,
            step_size=step_size,
            log_prob=log_prob,
        )
        return self.step(
            trajectory,
            time,
            condition,
            step_size=step_size,
            log_prob=log_prob,
        )

    @abstractmethod
    def velocity(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
    ) -> torch.Tensor:
        """Return the analytic generator velocity.

        The input is a floating ``(B,Tp,Da)`` trajectory and the output has the
        same shape, dtype, and device. ``time`` is a scalar or ``(B,)`` floating
        tensor in ``[0,1]``; the condition supplies ``global_cond``.
        """

        raise NotImplementedError

    @abstractmethod
    def step(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        step_size: float | torch.Tensor,
        log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Apply one deterministic forward local map.

        ``trajectory`` has shape ``(B,Tp,Da)``. ``step_size`` is an explicit
        finite Python float or matching rank-zero tensor in ``[0,1]``. The
        input ``log_prob`` has strict shape ``(B,)`` and the returned density is
        ``input_log_prob - applied_log_det``. ``log_det`` is the log absolute
        determinant of this forward map, also shaped ``(B,)``.
        """

        raise NotImplementedError

    def inverse_step(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        step_size: float | torch.Tensor,
        log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Apply one deterministic inverse local map when explicitly available.

        ``trajectory`` has shape ``(B,Tp,Da)`` and the returned trajectory is
        the inverse image with the same dtype and device. ``log_det`` is the
        log absolute determinant of this inverse Jacobian, so the returned
        density follows ``input_log_prob - applied_log_det`` and normally adds
        the corresponding forward log determinant. Macroscopic invertibility
        alone does not require subclasses to implement this optional operation.

        Raises:
            NotImplementedError: If the finite forward map is invertible but
                this backbone does not provide an explicit inverse algorithm.
        """

        del trajectory, time, condition, step_size, log_prob
        raise NotImplementedError(
            f"{type(self).__name__} is macroscopically invertible but does not implement inverse_step()."
        )

    def forward_uniform_chain(
        self, trajectory: torch.Tensor, condition: Condition, *, step_count: int, log_prob: torch.Tensor,
    ) -> InvertibleMapOutput | None:
        """Optionally execute an equivalent uniform finite-step chain.

        Args:
            trajectory: Floating starting chunk ``(B,Tp,Da)``.
            condition: Batch-aligned condition used by every local step.
            step_count: Positive number K of steps, at times i/K with h=1/K.
            log_prob: Matching starting log density ``(B,)``.

        Returns:
            Final trajectory, density and summed forward logdet when this
            capability is enabled; otherwise None to request ordinary steps.
            Callers requiring intermediate chain states use ordinary steps.
        """
        del trajectory, condition, step_count, log_prob
        return None

    def tensor_uniform_chain_executor(self, trajectory: torch.Tensor) -> TensorUniformChainExecutor | None:
        """Return an optional pure tensor chain for a compatible input context.

        Args:
            trajectory: Floating ``(B,Tp,Da)`` input defining dtype/device.

        Returns:
            A stable, transient executor reference, or None for ordinary
            execution. The default exposes no compiled-sampling capability.
        """
        del trajectory
        return None

    @contextmanager
    def no_grad_sampling_cache(self) -> Iterator[None]:
        """Provide an optional call-local cache for no-grad map sampling.

        Returns:
            A context manager that owns only transient values valid during one
            no-grad sampling call. The default capability stores nothing.

        Raises:
            RuntimeError: If a caller attempts to enter the cache while
                autograd is enabled.
        """

        if torch.is_grad_enabled():
            raise RuntimeError("no_grad_sampling_cache requires disabled autograd.")
        yield


class BlockTriangularActionMapBackbone(InvertibleActionMapBackbone):
    """Abstract two-block local-map capability for an exact triangular flow.

    The executed and lookahead blocks are deliberately exposed as separate
    methods.  A process depending on this interface can therefore construct
    the executed marginal without ever passing lookahead noise through the
    executed branch.  The lookahead methods receive the already generated
    executed action as a bounded context; its Jacobian is below the diagonal
    and consequently does not change the determinant of the executed block.
    The inherited full-map ``velocity``, ``step``, and ``inverse_step``
    contracts remain available for generic exact-map objectives.
    """

    @abstractmethod
    def executed_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        """Return only trainable parameters that can change the ``u`` map.

        The result deliberately excludes lookahead and cross-block context
        parameters.  SAC uses this capability to construct an optimizer for
        the exact executed marginal without inspecting a concrete backbone.
        """

        raise NotImplementedError

    @abstractmethod
    def executed_velocity(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
    ) -> torch.Tensor:
        """Return the executed-block velocity for ``(B,Tb,Da)`` input."""

        raise NotImplementedError

    @abstractmethod
    def lookahead_velocity(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        executed_trajectory: torch.Tensor,
    ) -> torch.Tensor:
        """Return lookahead velocity conditioned on bounded executed actions."""

        raise NotImplementedError

    @abstractmethod
    def executed_step(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        step_size: float | torch.Tensor,
        log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Apply one exact finite local map to the executed block."""

        raise NotImplementedError

    @abstractmethod
    def lookahead_step(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        executed_trajectory: torch.Tensor,
        *,
        step_size: float | torch.Tensor,
        log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Apply one exact finite local map to the conditioned lookahead block."""

        raise NotImplementedError

    @abstractmethod
    def executed_inverse_step(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        *,
        step_size: float | torch.Tensor,
        log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Invert one finite executed-block local map."""

        raise NotImplementedError

    @abstractmethod
    def lookahead_inverse_step(
        self,
        trajectory: torch.Tensor,
        time: torch.Tensor,
        condition: Condition,
        executed_trajectory: torch.Tensor,
        *,
        step_size: float | torch.Tensor,
        log_prob: torch.Tensor,
    ) -> InvertibleMapOutput:
        """Invert one finite lookahead-block local map with executed context."""

        raise NotImplementedError


def _validate_invertible_action_map_inputs(
    trajectory: torch.Tensor,
    time: torch.Tensor,
    condition: Condition,
    *,
    action_dim: int | None = None,
    prediction_horizon: int | None = None,
    global_cond_dim: int | None = None,
    step_size: float | torch.Tensor | None = None,
    log_prob: torch.Tensor | None = None,
) -> _ValidatedInvertibleActionMapInputs:
    """Validate and normalize the shared local-map tensor contract.

    Tensor dtype/device mismatches are rejected rather than converted. To
    avoid an implicit host synchronization on every CUDA forward, tensor value
    finiteness/range checks are left to tests and callers; the scalar
    ``step_size`` is checked synchronously because its contract is a Python
    control value. The returned ``time`` is always shaped ``(B,)``.
    """

    if trajectory.ndim != 3:
        raise ValueError(f"trajectory must have shape (B,Tp,Da), got {tuple(trajectory.shape)}.")
    if not trajectory.is_floating_point():
        raise ValueError(f"trajectory must use a floating dtype, got {trajectory.dtype}.")
    if action_dim is not None and trajectory.shape[-1] != action_dim:
        raise ValueError(f"trajectory must have action width {action_dim}, got {trajectory.shape[-1]}.")
    if prediction_horizon is not None and trajectory.shape[1] != prediction_horizon:
        raise ValueError(f"trajectory must have prediction horizon {prediction_horizon}, got {trajectory.shape[1]}.")
    batch_size = trajectory.shape[0]
    if time.ndim == 0:
        time_vector = time.expand(batch_size)
    elif time.ndim == 1 and time.shape[0] == batch_size:
        time_vector = time
    else:
        raise ValueError(f"time must be a scalar or have shape ({batch_size},), got {tuple(time.shape)}.")
    if not time_vector.is_floating_point():
        raise ValueError(f"time must use a floating dtype, got {time.dtype}.")
    _require_same_tensor_contract(time_vector, trajectory, "time", "trajectory")

    global_cond = condition.global_cond
    if global_cond is None:
        raise ValueError("Local-map action backbones require condition.global_cond.")
    if global_cond.ndim != 2 or global_cond.shape[0] != batch_size:
        raise ValueError(f"condition.global_cond must have shape ({batch_size},Dc), got {tuple(global_cond.shape)}.")
    if global_cond_dim is not None and global_cond.shape[1] != global_cond_dim:
        raise ValueError(f"condition.global_cond must have width {global_cond_dim}, got {global_cond.shape[1]}.")
    if not global_cond.is_floating_point():
        raise ValueError(f"condition.global_cond must use a floating dtype, got {global_cond.dtype}.")
    _require_same_tensor_contract(global_cond, trajectory, "condition.global_cond", "trajectory")

    normalized_step_size: torch.Tensor | None = None
    if step_size is not None:
        normalized_step_size = _normalize_step_size(step_size, trajectory)

    if log_prob is not None:
        if log_prob.ndim != 1 or log_prob.shape[0] != batch_size:
            raise ValueError(f"log_prob must have shape ({batch_size},), got {tuple(log_prob.shape)}.")
        if not log_prob.is_floating_point():
            raise ValueError(f"log_prob must use a floating dtype, got {log_prob.dtype}.")
        _require_same_tensor_contract(log_prob, trajectory, "log_prob", "trajectory")

    return _ValidatedInvertibleActionMapInputs(
        time=time_vector,
        global_cond=global_cond,
        step_size=normalized_step_size,
        log_prob=log_prob,
    )


def _normalize_step_size(step_size: float | torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Normalize and synchronously validate one explicit local step size."""

    if isinstance(step_size, float):
        numeric_value = step_size
        if not math.isfinite(numeric_value) or not 0.0 <= numeric_value <= 1.0:
            raise ValueError(f"step_size must be finite and in [0,1], got {numeric_value!r}.")
        return reference.new_tensor(numeric_value)
    if not isinstance(step_size, torch.Tensor):
        raise ValueError("step_size must be a Python float or rank-zero floating tensor.")
    if step_size.ndim != 0:
        raise ValueError(f"step_size tensor must be rank zero, got shape {tuple(step_size.shape)}.")
    if not step_size.is_floating_point():
        raise ValueError(f"step_size tensor must use a floating dtype, got {step_size.dtype}.")
    _require_same_tensor_contract(step_size, reference, "step_size", "trajectory")
    numeric_value = float(step_size.detach().item())
    if not math.isfinite(numeric_value) or not 0.0 <= numeric_value <= 1.0:
        raise ValueError(f"step_size must be finite and in [0,1], got {numeric_value!r}.")
    return step_size


def _require_same_tensor_contract(
    value: torch.Tensor,
    reference: torch.Tensor,
    value_name: str,
    reference_name: str,
) -> None:
    """Require exact dtype and device equality for two tensors."""

    if value.dtype != reference.dtype:
        raise ValueError(
            f"{value_name} dtype must match {reference_name}: expected {reference.dtype}, got {value.dtype}."
        )
    if value.device != reference.device:
        raise ValueError(
            f"{value_name} device must match {reference_name}: expected {reference.device}, got {value.device}."
        )


__all__ = [
    "BlockTriangularActionMapBackbone",
    "InvertibleActionMapBackbone",
    "InvertibleMapOutput",
]
