"""Composable monotone scalar maps for causal local-flow backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Literal, cast

import torch

from dp_modified.backbones.rational_quadratic_spline import rational_quadratic_spline, rqs_inverse_requires_replay, rqs_inverse_replay_mask


@dataclass(frozen=True)
class ScalarMapOutput:
    """Endpoint values and elementwise forward log derivatives.

    Both tensors have the same floating shape, dtype, and device as the scalar
    input passed to :meth:`MonotoneScalarMap.apply`.
    """

    values: torch.Tensor
    log_derivative: torch.Tensor


@dataclass(frozen=True)
class ScalarMapInverseOutput:
    """Recovered values and elementwise inverse log derivatives.

    Both tensors have the same floating shape, dtype, and device as the scalar
    output passed to :meth:`MonotoneScalarMap.inverse_step`.
    """

    values: torch.Tensor
    log_derivative: torch.Tensor


class MonotoneScalarMap(ABC):
    """Stateless strategy mapping predicted raw parameters to scalar maps.

    A causal conditioner owns and predicts the raw parameters. Implementations
    own only their parameter constraints and scalar mathematics, so composing a
    strategy does not add registered parameters or alter backbone state-dict
    keys.
    """

    @property
    def supports_implicit_inverse(self) -> bool:
        """Return whether this scalar family supports the shared first-order VJP."""

        return False

    @property
    def zero_initial_output_rows(self) -> tuple[int, ...]:
        """Return conditioner output rows requiring zero weight/bias at initialization."""

        return ()

    def inverse_requires_replay(
        self, outputs: torch.Tensor, recovered: torch.Tensor,
        raw_parameters: torch.Tensor, step_size: torch.Tensor,
    ) -> bool:
        """Decide whether a supported implicit inverse must replay ordinary AD.

        Args:
            outputs: Floating inverse outputs ``(B,D)``.
            recovered: Matching recovered coordinates ``(B,D)``.
            raw_parameters: Matching rates ``(B,D,raw_parameter_dim)``.
            step_size: Matching floating rank-zero local step.

        Returns:
            A whole-core replay decision for an opted-in scalar family.
            Unsupported families raise instead of silently claiming smoothness.
        """

        raise NotImplementedError("This scalar map does not support implicit inverse differentiation.")

    def inverse_replay_rows(
        self, outputs: torch.Tensor, recovered: torch.Tensor,
        raw_parameters: torch.Tensor, step_size: torch.Tensor,
    ) -> torch.Tensor | None:
        """Optionally expose independent whole-row replay capability.

        Args:
            outputs: Floating inverse coordinates ``(B,D)``.
            recovered: Matching recovered coordinates.
            raw_parameters: Matching reconstructed rates ``(B,D,R)``.
            step_size: Matching floating scalar local step.

        Returns:
            Boolean ``(B,)`` on the input device for opted-in maps; ``None``
            retains the existing whole-core replay decision for other maps.
        """
        return None

    @property
    @abstractmethod
    def raw_parameter_dim(self) -> int:
        """Return the final-axis width required for one scalar map."""

        raise NotImplementedError

    @property
    def supports_interpolated_inverse(self) -> bool:
        """Return whether the identity/endpoint interpolation has an explicit inverse."""

        return False

    @property
    def supports_step_inverse(self) -> bool:
        """Return whether this strategy implements an explicit finite-step inverse."""

        return self.supports_interpolated_inverse

    @abstractmethod
    def apply(self, values: torch.Tensor, raw_parameters: torch.Tensor) -> ScalarMapOutput:
        """Apply endpoint maps to floating values.

        Args:
            values: Scalar inputs with arbitrary shape ``S``.
            raw_parameters: Conditioner outputs with shape
                ``(*S, raw_parameter_dim)`` and the same dtype/device.

        Returns:
            Endpoint values and elementwise forward log derivatives, both with
            shape ``S`` and matching dtype/device.
        """

        raise NotImplementedError

    def generator(self, values: torch.Tensor, raw_parameters: torch.Tensor) -> torch.Tensor:
        """Return the endpoint displacement used as the default generator.

        Args:
            values: Floating scalar inputs with arbitrary shape ``S``.
            raw_parameters: Conditioner outputs with shape
                ``(*S, raw_parameter_dim)`` and the same dtype/device as
                ``values``.

        Returns:
            Endpoint displacement ``apply(values, raw_parameters).values -
            values`` with shape ``S`` and matching dtype/device. The default
            is the historical affine/RQS homotopy generator.
        """

        _validate_scalar_map_inputs(values, raw_parameters, self.raw_parameter_dim)
        generator = self.apply(values, raw_parameters).values - values
        _validate_scalar_tensor(generator, values, "scalar-map generator")
        return generator

    def forward_step(
        self,
        values: torch.Tensor,
        raw_parameters: torch.Tensor,
        step_size: torch.Tensor,
    ) -> ScalarMapOutput:
        """Apply one finite scalar-map step with its exact log derivative.

        Args:
            values: Floating scalar inputs with arbitrary shape ``S``.
            raw_parameters: Conditioner outputs with shape
                ``(*S, raw_parameter_dim)`` and the same dtype/device as
                ``values``.
            step_size: Floating rank-zero local step ``h`` in ``[0,1]`` with
                the same dtype/device as ``values``.

        Returns:
            Finite-step values and elementwise ``log|derivative|``, both
            shaped ``S`` and matching ``values``. The default is the existing
            identity/endpoint homotopy used by affine and RQS maps.
        """

        _validate_scalar_map_inputs(values, raw_parameters, self.raw_parameter_dim)
        _validate_step_size(step_size, values)
        if _is_zero_step(step_size):
            return ScalarMapOutput(values=values, log_derivative=torch.zeros_like(values))
        endpoint = self.apply(values, raw_parameters)
        transformed = (1.0 - step_size) * values + step_size * endpoint.values
        derivative = (1.0 - step_size) + step_size * torch.exp(endpoint.log_derivative)
        output = ScalarMapOutput(values=transformed, log_derivative=torch.log(derivative))
        _validate_scalar_map_output(output, values, "finite scalar-map output")
        return output

    def inverse_step(
        self,
        outputs: torch.Tensor,
        raw_parameters: torch.Tensor,
        step_size: torch.Tensor,
    ) -> ScalarMapInverseOutput:
        """Invert one finite scalar-map step when the strategy supports it.

        Args:
            outputs: Floating finite-step outputs with arbitrary shape ``S``.
            raw_parameters: Conditioner outputs with shape
                ``(*S, raw_parameter_dim)`` and the same dtype/device as
                ``outputs``.
            step_size: Floating rank-zero local step ``h`` in ``[0,1]`` with
                the same dtype/device as ``outputs``.

        Returns:
            Recovered inputs and elementwise inverse log derivatives, both
            shaped ``S`` and matching ``outputs``.

        Raises:
            NotImplementedError: If this strategy does not provide an
                explicit inverse for its finite-step family.
        """

        _validate_scalar_map_inputs(outputs, raw_parameters, self.raw_parameter_dim)
        _validate_step_size(step_size, outputs)
        if not self.supports_step_inverse:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement an explicit inverse for its finite-step map."
            )
        return self.inverse_interpolated(outputs, raw_parameters, step_size)

    def inverse_interpolated(
        self,
        outputs: torch.Tensor,
        raw_parameters: torch.Tensor,
        step_size: torch.Tensor,
    ) -> ScalarMapInverseOutput:
        """Invert ``(1-h)*x + h*endpoint(x)`` when explicitly supported.

        Args:
            outputs: Floating interpolation outputs with arbitrary shape ``S``.
            raw_parameters: Causally conditioned raw parameters with shape
                ``(*S, raw_parameter_dim)``.
            step_size: Floating rank-zero tensor ``h`` in ``[0,1]`` matching
                ``outputs`` dtype/device.

        Returns:
            Recovered inputs and inverse log derivatives, both shaped ``S``.

        Raises:
            NotImplementedError: If the scalar family is mathematically
                invertible but does not provide an explicit inverse for the
                identity/endpoint interpolation.
        """

        del outputs, raw_parameters, step_size
        raise NotImplementedError(
            f"{type(self).__name__} does not implement an explicit inverse for its finite-step interpolation."
        )


@dataclass(frozen=True)
class RationalQuadraticSplineScalarMap(MonotoneScalarMap):
    """Monotone RQS with identity tails and explicit endpoint semantics.

    ``raw_parameter_dim`` is 3K+1 for learned endpoints, 3K-1 for unit
    endpoints. Unit mode uses admitted FP32/64 arithmetic without autocast,
    fixed cumulative endpoints and unclamped analytic inverse roots.
    """

    bins: int = 16
    tail_bound: float = 8.0
    min_bin_width: float = 1.0e-3
    min_bin_height: float = 1.0e-3
    min_derivative: float = 1.0e-3
    max_log_derivative: float = 3.0
    endpoint_derivatives: Literal["learned", "unit"] = "learned"

    def __post_init__(self) -> None:
        """Validate spline geometry, derivative bounds and endpoint mode.

        Returns:
            None after validating the scalar's immutable construction options.
        """

        if not isinstance(self.bins, int) or isinstance(self.bins, bool) or self.bins <= 1:
            raise ValueError(f"bins must be an integer greater than one, got {self.bins!r}.")
        if self.endpoint_derivatives not in ("learned", "unit"):
            raise ValueError("endpoint_derivatives must be learned or unit.")
        _require_positive_finite(self.tail_bound, "tail_bound")
        _require_positive_finite(self.min_bin_width, "min_bin_width")
        _require_positive_finite(self.min_bin_height, "min_bin_height")
        _require_positive_finite(self.min_derivative, "min_derivative")
        _require_positive_finite(self.max_log_derivative, "max_log_derivative")
        if self.bins * self.min_bin_width >= 2.0 * self.tail_bound:
            raise ValueError("min_bin_width is incompatible with bins and tail_bound.")
        if self.bins * self.min_bin_height >= 2.0 * self.tail_bound:
            raise ValueError("min_bin_height is incompatible with bins and tail_bound.")
        if self.min_derivative >= 1.0:
            raise ValueError("min_derivative must be less than one.")

    @property
    def raw_parameter_dim(self) -> int:
        """Return the widths, heights, and nonconstant derivative width.

        Returns:
            3K+1 for learned endpoints or 3K-1 for constant unit endpoints.
        """

        return 3 * self.bins + (1 if self.endpoint_derivatives == "learned" else -1)

    def apply(self, values: torch.Tensor, raw_parameters: torch.Tensor) -> ScalarMapOutput:
        """Apply the configured RQS endpoint map.

        Args:
            values: Floating scalar inputs with arbitrary shape ``S``.
            raw_parameters: Raw spline values with shape
                ``(*S,raw_parameter_dim)`` and matching dtype/device.

        Returns:
            RQS endpoint values and elementwise forward log derivatives,
            shaped ``S``.
        """

        _validate_scalar_map_inputs(values, raw_parameters, self.raw_parameter_dim)
        endpoint, log_derivative = rational_quadratic_spline(
            values,
            raw_parameters,
            inverse=False,
            bins=self.bins,
            tail_bound=self.tail_bound,
            min_bin_width=self.min_bin_width,
            min_bin_height=self.min_bin_height,
            min_derivative=self.min_derivative,
            max_log_derivative=self.max_log_derivative,
            endpoint_derivatives=self.endpoint_derivatives,
        )
        output = ScalarMapOutput(values=endpoint, log_derivative=log_derivative)
        _validate_scalar_map_output(output, values, "RQS scalar-map output")
        return output


@dataclass(frozen=True)
class StepParameterizedRationalQuadraticSplineScalarMap(RationalQuadraticSplineScalarMap):
    """Identity-centered direct RQS family parameterized by finite step size.

    The conditioner raw values are bounded into rates, multiplied by the
    supplied local step, and then passed to the existing identity-centered RQS
    kernel. This strategy is stateless and therefore adds no checkpoint keys.
    """

    rate_bound: float = 32.0

    @property
    def supports_implicit_inverse(self) -> bool:
        """Return true for the verified concrete rate-RQS implementation."""

        return type(self) is StepParameterizedRationalQuadraticSplineScalarMap

    def __post_init__(self) -> None:
        """Validate RQS geometry and the positive finite raw-rate bound.

        Returns:
            ``None`` after validating all inherited spline options and
            ``rate_bound``.

        Raises:
            ValueError: If any inherited spline option or ``rate_bound`` is
                invalid.
        """

        super().__post_init__()
        _require_positive_finite(self.rate_bound, "rate_bound")

    @property
    def supports_step_inverse(self) -> bool:
        """Return true because direct RQS steps have an analytic inverse."""

        return True

    def apply(self, values: torch.Tensor, raw_parameters: torch.Tensor) -> ScalarMapOutput:
        """Apply the bounded-rate direct RQS endpoint at ``h=1``.

        Args:
            values: Floating scalar inputs with arbitrary shape ``S``.
            raw_parameters: Conditioner raw rates with shape
                ``(*S,raw_parameter_dim)`` and matching dtype/device.

        Returns:
            Endpoint values and elementwise forward log derivatives, both
            shaped ``S`` and matching ``values``. The endpoint is the direct
            RQS map with bounded raw rates.
        """

        output = self._direct_forward(values, raw_parameters, values.new_ones(()))
        _validate_scalar_map_output(output, values, "direct RQS endpoint output")
        return output

    def generator(self, values: torch.Tensor, raw_parameters: torch.Tensor) -> torch.Tensor:
        """Return the exact rank-zero JVP of the direct RQS family at ``h=0``.

        Args:
            values: Floating scalar inputs with arbitrary shape ``S``.
            raw_parameters: Conditioner raw rates with shape
                ``(*S,raw_parameter_dim)`` and matching dtype/device.

        Returns:
            ``d S_h(values; raw_parameters) / dh`` at ``h=0`` with shape
            ``S`` and matching dtype/device. ``create_graph=True`` preserves
            gradients to both ``values`` and ``raw_parameters``. If every
            value is in an identity tail (``abs(value) > tail_bound``), the
            exact result is zero and retains differentiable zero connections
            to both input tensors; mixed-tail inputs use the strict JVP path.

        Raises:
            ValueError: If the scalar tensor contract or the finite JVP result
                is invalid.
        """

        _validate_scalar_map_inputs(values, raw_parameters, self.raw_parameter_dim)
        if bool(values.abs().gt(self.tail_bound).all().item()):
            zero_generator = values.mul(0.0) + raw_parameters.mul(0.0).sum(dim=-1)
            _validate_scalar_tensor(zero_generator, values, "RQS generator")
            return zero_generator
        zero = values.new_zeros(())

        def direct_map(step: torch.Tensor) -> torch.Tensor:
            return self._direct_forward(values, raw_parameters, step).values

        _, generator = torch.autograd.functional.jvp(
            direct_map,
            zero,
            v=values.new_ones(()),
            create_graph=True,
            strict=True,
        )
        generator = cast(torch.Tensor, generator)
        _validate_scalar_tensor(generator, values, "RQS generator")
        return generator

    def forward_step(
        self,
        values: torch.Tensor,
        raw_parameters: torch.Tensor,
        step_size: torch.Tensor,
    ) -> ScalarMapOutput:
        """Apply one bounded-rate direct RQS finite step.

        Args:
            values: Floating scalar inputs with arbitrary shape ``S``.
            raw_parameters: Conditioner raw rates with shape
                ``(*S,raw_parameter_dim)`` and matching dtype/device.
            step_size: Floating rank-zero local step ``h`` in ``[0,1]`` with
                the same dtype/device as ``values``.

        Returns:
            Direct RQS values and exact elementwise forward log derivatives,
            both shaped ``S`` and matching ``values``. ``h=0`` returns the
            input and exact zero log derivative.
        """

        _validate_scalar_map_inputs(values, raw_parameters, self.raw_parameter_dim)
        _validate_step_size(step_size, values)
        if _is_zero_step(step_size):
            return ScalarMapOutput(values=values, log_derivative=torch.zeros_like(values))
        output = self._direct_forward(values, raw_parameters, step_size)
        _validate_scalar_map_output(output, values, "direct RQS forward-step output")
        return output

    def inverse_step(
        self,
        outputs: torch.Tensor,
        raw_parameters: torch.Tensor,
        step_size: torch.Tensor,
    ) -> ScalarMapInverseOutput:
        """Invert one bounded-rate direct RQS finite step analytically.

        Args:
            outputs: Floating direct-RQS outputs with arbitrary shape ``S``.
            raw_parameters: Conditioner raw rates with shape
                ``(*S,raw_parameter_dim)`` and matching dtype/device.
            step_size: Floating rank-zero local step ``h`` in ``[0,1]`` with
                the same dtype/device as ``outputs``.

        Returns:
            Recovered inputs and exact elementwise inverse log derivatives,
            both shaped ``S`` and matching ``outputs``. ``h=0`` returns the
            input and exact zero inverse log derivative.
        """

        _validate_scalar_map_inputs(outputs, raw_parameters, self.raw_parameter_dim)
        _validate_step_size(step_size, outputs)
        if _is_zero_step(step_size):
            return ScalarMapInverseOutput(values=outputs, log_derivative=torch.zeros_like(outputs))
        bounded_rates = self._bounded_rates(raw_parameters)
        scaled_raw = step_size * bounded_rates
        values, log_derivative = rational_quadratic_spline(
            outputs,
            scaled_raw,
            inverse=True,
            bins=self.bins,
            tail_bound=self.tail_bound,
            min_bin_width=self.min_bin_width,
            min_bin_height=self.min_bin_height,
            min_derivative=self.min_derivative,
            max_log_derivative=self.max_log_derivative,
            endpoint_derivatives=self.endpoint_derivatives,
        )
        result = ScalarMapInverseOutput(values=values, log_derivative=log_derivative)
        _validate_scalar_map_inverse_output(result, outputs, "direct RQS inverse-step output")
        return result

    def _direct_forward(
        self,
        values: torch.Tensor,
        raw_parameters: torch.Tensor,
        step_size: torch.Tensor,
    ) -> ScalarMapOutput:
        """Evaluate direct RQS without the public zero-step fast path.

        Args:
            values: Floating scalar inputs with arbitrary shape ``S``.
            raw_parameters: Conditioner raw rates with shape
                ``(*S,raw_parameter_dim)`` and matching dtype/device.
            step_size: Rank-zero local step used to scale bounded raw rates.

        Returns:
            Direct RQS values and elementwise forward log derivatives, both
            shaped ``S`` and matching ``values``. This private path remains
            differentiable with respect to ``step_size`` for the generator
            JVP.
        """

        _validate_scalar_map_inputs(values, raw_parameters, self.raw_parameter_dim)
        bounded_rates = self._bounded_rates(raw_parameters)
        endpoint, log_derivative = rational_quadratic_spline(
            values,
            step_size * bounded_rates,
            inverse=False,
            bins=self.bins,
            tail_bound=self.tail_bound,
            min_bin_width=self.min_bin_width,
            min_bin_height=self.min_bin_height,
            min_derivative=self.min_derivative,
            max_log_derivative=self.max_log_derivative,
            endpoint_derivatives=self.endpoint_derivatives,
        )
        return ScalarMapOutput(values=endpoint, log_derivative=log_derivative)

    def _bounded_rates(self, raw_parameters: torch.Tensor) -> torch.Tensor:
        """Convert finite conditioner values into bounded RQS raw rates.

        Args:
            raw_parameters: Finite conditioner outputs with final width
                ``raw_parameter_dim`` (3K+1 learned or 3K-1 unit).

        Returns:
            Raw-rate tensor with the same shape, dtype, and device, bounded to
            ``[-rate_bound, rate_bound]`` elementwise.
        """

        return self.rate_bound * torch.tanh(raw_parameters / self.rate_bound)

    def inverse_requires_replay(
        self, outputs: torch.Tensor, recovered: torch.Tensor,
        raw_parameters: torch.Tensor, step_size: torch.Tensor,
    ) -> bool:
        """Check known branch hazards for first-order implicit differentiation.

        Args:
            outputs: Floating inverse outputs shaped ``(B,D)``.
            recovered: Recovered inputs shaped ``(B,D)`` with matching dtype/device.
            raw_parameters: Reconstructed rates ``(B,D,raw_parameter_dim)``.
            step_size: Matching rank-zero floating local map fraction.

        Returns:
            Whether the entire causal core must replay ordinary inverse AD.
            Call under no-grad; this is a conservative, finite-coverage guard.
        """

        return rqs_inverse_requires_replay(
            outputs, recovered, step_size * self._bounded_rates(raw_parameters),
            bins=self.bins, tail_bound=self.tail_bound, min_bin_width=self.min_bin_width,
            min_bin_height=self.min_bin_height, min_derivative=self.min_derivative,
            max_log_derivative=self.max_log_derivative,
            endpoint_derivatives=self.endpoint_derivatives,
        )


    def inverse_replay_rows(
        self, outputs: torch.Tensor, recovered: torch.Tensor,
        raw_parameters: torch.Tensor, step_size: torch.Tensor,
    ) -> torch.Tensor | None:
        """Expose the actual unit-RQS guard without changing learned endpoints.

        Args:
            outputs: Floating inverse coordinates ``(B,D)``.
            recovered: Matching recovered coordinates.
            raw_parameters: Matching reconstructed rates ``(B,D,raw_parameter_dim)``.
            step_size: Matching floating scalar local step.

        Returns:
            Boolean hazardous-row mask ``(B,)`` for unit endpoints; ``None``
            for learned endpoints, whose whole-core behavior is unchanged.
        """
        if self.endpoint_derivatives != "unit":
            return None
        return rqs_inverse_replay_mask(
            outputs, recovered, step_size * self._bounded_rates(raw_parameters),
            bins=self.bins, tail_bound=self.tail_bound, min_bin_width=self.min_bin_width,
            min_bin_height=self.min_bin_height, min_derivative=self.min_derivative,
            max_log_derivative=self.max_log_derivative, endpoint_derivatives=self.endpoint_derivatives,
        ).any(dim=1)


def _validate_scalar_map_inputs(
    values: torch.Tensor,
    raw_parameters: torch.Tensor,
    raw_parameter_dim: int,
) -> None:
    """Validate scalar values and their raw parameter tensor contract.

    Args:
        values: Candidate floating scalar tensor with arbitrary shape ``S``.
        raw_parameters: Candidate conditioner tensor expected to have shape
            ``(*S, raw_parameter_dim)``.
        raw_parameter_dim: Required final-axis width.

    Returns:
        ``None`` after shape, floating dtype, dtype/device equality, and finite
        value validation.

    Raises:
        ValueError: If any scalar-map input contract is violated.
    """

    expected_shape = (*values.shape, raw_parameter_dim)
    if raw_parameters.shape != expected_shape:
        raise ValueError(f"raw_parameters must have shape {expected_shape}, got {tuple(raw_parameters.shape)}.")
    if not values.is_floating_point() or not raw_parameters.is_floating_point():
        raise ValueError("values and raw_parameters must use floating dtypes.")
    if raw_parameters.dtype != values.dtype:
        raise ValueError(
            f"raw_parameters dtype must match values: expected {values.dtype}, got {raw_parameters.dtype}."
        )
    if raw_parameters.device != values.device:
        raise ValueError(
            f"raw_parameters device must match values: expected {values.device}, got {raw_parameters.device}."
        )
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError("values must contain only finite values.")
    if not bool(torch.isfinite(raw_parameters).all().item()):
        raise ValueError("raw_parameters must contain only finite values.")


def _validate_step_size(step_size: torch.Tensor, reference: torch.Tensor) -> None:
    """Require one finite rank-zero step tensor matching a scalar input.

    Args:
        step_size: Candidate local step tensor.
        reference: Floating scalar tensor defining required dtype/device.

    Returns:
        ``None`` after confirming rank, dtype/device, finiteness, and the
        closed interval ``[0,1]``.

    Raises:
        ValueError: If the step tensor is not a valid local step.
    """

    if step_size.ndim != 0:
        raise ValueError(f"step_size must be rank zero, got shape {tuple(step_size.shape)}.")
    if not step_size.is_floating_point():
        raise ValueError(f"step_size must use a floating dtype, got {step_size.dtype}.")
    if step_size.dtype != reference.dtype:
        raise ValueError(
            f"step_size dtype must match values: expected {reference.dtype}, got {step_size.dtype}."
        )
    if step_size.device != reference.device:
        raise ValueError(
            f"step_size device must match values: expected {reference.device}, got {step_size.device}."
        )
    numeric_step = float(step_size.detach().item())
    if not math.isfinite(numeric_step) or not 0.0 <= numeric_step <= 1.0:
        raise ValueError(f"step_size must be finite and in [0,1], got {numeric_step!r}.")


def _is_zero_step(step_size: torch.Tensor) -> bool:
    """Return whether one validated rank-zero step is exactly zero.

    Args:
        step_size: A previously validated rank-zero local step tensor.

    Returns:
        ``True`` only when the numeric step is exactly ``0.0``.
    """

    return not step_size.requires_grad and float(step_size.detach().item()) == 0.0


def _validate_scalar_tensor(value: torch.Tensor, reference: torch.Tensor, name: str) -> None:
    """Validate one scalar-map tensor's shape, dtype, device, and finiteness.

    Args:
        value: Strategy-produced floating tensor.
        reference: Floating tensor defining expected shape, dtype, and device.
        name: Contract field name used in validation errors.

    Returns:
        ``None`` after all scalar tensor invariants pass.

    Raises:
        ValueError: If shape, dtype, device, floating type, or finiteness is
            invalid.
    """

    if value.shape != reference.shape:
        raise ValueError(f"{name} must have shape {tuple(reference.shape)}, got {tuple(value.shape)}.")
    if value.dtype != reference.dtype:
        raise ValueError(f"{name} dtype must match values: expected {reference.dtype}, got {value.dtype}.")
    if value.device != reference.device:
        raise ValueError(f"{name} device must match values: expected {reference.device}, got {value.device}.")
    if not value.is_floating_point():
        raise ValueError(f"{name} must use a floating dtype, got {value.dtype}.")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must contain only finite values.")


def _validate_scalar_map_output(output: ScalarMapOutput, reference: torch.Tensor, name: str) -> None:
    """Validate both tensors in one forward scalar-map result.

    Args:
        output: Strategy-produced values and forward log derivatives.
        reference: Input scalar tensor defining the expected tensor contract.
        name: Contract field prefix used in validation errors.

    Returns:
        ``None`` after validating both output tensors.
    """

    _validate_scalar_tensor(output.values, reference, f"{name}.values")
    _validate_scalar_tensor(output.log_derivative, reference, f"{name}.log_derivative")


def _validate_scalar_map_inverse_output(
    output: ScalarMapInverseOutput,
    reference: torch.Tensor,
    name: str,
) -> None:
    """Validate both tensors in one inverse scalar-map result.

    Args:
        output: Strategy-produced recovered values and inverse log
            derivatives.
        reference: Output scalar tensor defining expected shape, dtype, and
            device.
        name: Contract field prefix used in validation errors.

    Returns:
        ``None`` after validating both output tensors.
    """

    _validate_scalar_tensor(output.values, reference, f"{name}.values")
    _validate_scalar_tensor(output.log_derivative, reference, f"{name}.log_derivative")


def _require_positive_finite(value: float, name: str) -> None:
    """Require one positive finite scalar strategy option."""

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")


__all__ = [
    "MonotoneScalarMap",
    "RationalQuadraticSplineScalarMap",
    "ScalarMapInverseOutput",
    "ScalarMapOutput",
    "StepParameterizedRationalQuadraticSplineScalarMap",
]
