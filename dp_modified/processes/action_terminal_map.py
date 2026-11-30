"""Stateless exact terminal maps for normalized action trajectories."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

import torch

from dp_modified.core.density import stable_tanh_log_abs_det_jacobian


@dataclass(frozen=True)
class IdentityActionTerminalMapConfig:
    """Configuration for an unchanged terminal action trajectory."""


@dataclass(frozen=True)
class TanhActionTerminalMapConfig:
    """Configuration for the elementwise ``tanh`` action output map.

    The forward map is a bijection from finite pre-squash coordinates to the
    mathematical action domain ``(-1, 1)``.  Its inverse deliberately rejects
    the endpoints instead of clipping them, which keeps arbitrary-action
    density evaluation exact. ``training_epsilon`` is used only to represent
    source demonstrations recorded exactly at an action bound during IL
    target preparation; it never changes the forward map or its density.
    """

    training_epsilon: float = 1.0e-6

    def __post_init__(self) -> None:
        """Validate the finite interior surrogate used for endpoint targets."""

        if (
            isinstance(self.training_epsilon, bool)
            or not isinstance(self.training_epsilon, (int, float))
            or not math.isfinite(float(self.training_epsilon))
            or not 0.0 < float(self.training_epsilon) < 1.0
        ):
            raise ValueError(
                "training_epsilon must be a finite number strictly between zero and one, "
                f"got {self.training_epsilon!r}."
            )


ActionTerminalMapConfig = (
    IdentityActionTerminalMapConfig
    | TanhActionTerminalMapConfig
)


@dataclass(frozen=True)
class ActionTerminalMapOutput:
    """One mapped trajectory and the called direction's per-sample log-det.

    ``trajectory`` has floating shape ``(B,Tp,Da)``. ``log_det`` has shape
    ``(B,)`` and equals the log absolute determinant of the Jacobian for the
    requested forward or inverse direction. A bounded map may expose
    per-sample ``numerical_surrogate_count`` and
    ``numerical_surrogate_max_abs_input`` when represented actions require
    canonical inverse coordinates because of near-bound quantization. Values
    that round to endpoints are additionally replaced by the nearest
    representable interior values.
    """

    trajectory: torch.Tensor
    log_det: torch.Tensor
    numerical_surrogate_count: torch.Tensor | None = None
    numerical_surrogate_max_abs_input: torch.Tensor | None = None


@dataclass(frozen=True)
class ReparameterizedActionTerminalMapOutput:
    """Terminal output with continuous-real sampled-action density semantics.

    ``trajectory`` is finite and has the input shape/dtype/device.
    ``real_forward_log_det`` has shape ``(B,)`` and is the forward Jacobian
    evaluated at the original real-valued input, never at a canonical inverse
    of its floating output. Optional diagnostic tensors have shape ``(B,)``;
    counts are non-negative integer tensors and the maximum uses the input
    dtype to record the largest mismatched input magnitude per sample.
    """

    trajectory: torch.Tensor
    real_forward_log_det: torch.Tensor
    canonical_mismatch_count: torch.Tensor | None = None
    endpoint_surrogate_count: torch.Tensor | None = None
    canonical_mismatch_max_abs_input: torch.Tensor | None = None


@dataclass(frozen=True)
class _TanhForwardComputation:
    """Shared bounded trajectory and both distinct tanh density ledgers."""

    trajectory: torch.Tensor
    canonical_log_det: torch.Tensor
    real_forward_log_det: torch.Tensor
    numerical_surrogate_count: torch.Tensor
    numerical_surrogate_max_abs_input: torch.Tensor
    canonical_mismatch_count: torch.Tensor
    endpoint_surrogate_count: torch.Tensor
    canonical_mismatch_max_abs_input: torch.Tensor


class ActionTerminalMap(ABC):
    """Exact deterministic coordinate map applied after the learned flow."""

    @abstractmethod
    def forward(self, trajectory: torch.Tensor) -> ActionTerminalMapOutput:
        """Map normalized pre-terminal actions to deployed actions.

        Args:
            trajectory: Finite floating actions with shape ``(B,Tp,Da)``.

        Returns:
            Forward trajectory and forward per-sample Jacobian log-det.
        """

        raise NotImplementedError

    @abstractmethod
    def inverse(self, trajectory: torch.Tensor) -> ActionTerminalMapOutput:
        """Map deployed normalized actions back to learned-flow coordinates.

        Args:
            trajectory: Finite floating actions with shape ``(B,Tp,Da)``.

        Returns:
            Inverse trajectory and inverse per-sample Jacobian log-det.
        """

        raise NotImplementedError

    @abstractmethod
    def forward_reparameterized(
        self,
        trajectory: torch.Tensor,
    ) -> ReparameterizedActionTerminalMapOutput:
        """Map a sampled real input and return its original-input log-det.

        Args:
            trajectory: Finite floating pre-terminal actions `(B,Tp,Da)`.

        Returns:
            Same-shape mapped actions and continuous-real forward density
            diagnostics, with the log determinant shaped `(B,)`.
        """

        raise NotImplementedError


class IdentityActionTerminalMap(ActionTerminalMap):
    """Identity action map with zero log determinant."""

    def __init__(self, config: IdentityActionTerminalMapConfig | None = None) -> None:
        """Construct the parameter-free identity map.

        Args:
            config: Optional empty identity configuration.

        Returns:
            ``None``; this object owns no parameters, buffers, or RNG state.
        """

        self.config = IdentityActionTerminalMapConfig() if config is None else config
        if not isinstance(self.config, IdentityActionTerminalMapConfig):
            raise ValueError(
                "IdentityActionTerminalMap requires IdentityActionTerminalMapConfig, "
                f"got {type(self.config).__name__}."
            )

    def forward(self, trajectory: torch.Tensor) -> ActionTerminalMapOutput:
        """Return a validated trajectory unchanged with zero forward log-det."""

        _validate_trajectory(trajectory)
        return ActionTerminalMapOutput(
            trajectory=trajectory,
            log_det=trajectory.new_zeros((trajectory.shape[0],)),
        )

    def inverse(self, trajectory: torch.Tensor) -> ActionTerminalMapOutput:
        """Return a validated trajectory unchanged with zero inverse log-det."""

        return self.forward(trajectory)

    def forward_reparameterized(
        self,
        trajectory: torch.Tensor,
    ) -> ReparameterizedActionTerminalMapOutput:
        """Return identity samples with zero continuous-real forward log-det.

        Args:
            trajectory: Finite float32/float64 actions shaped ``(B,Tp,Da)``.

        Returns:
            The same tensor object and a zero real-forward log determinant
            shaped ``(B,)`` on its dtype/device, with no diagnostics.

        Raises:
            ValueError: If the trajectory shape, dtype, or values are invalid.
        """

        output = self.forward(trajectory)
        return ReparameterizedActionTerminalMapOutput(
            trajectory=output.trajectory,
            real_forward_log_det=output.log_det,
        )


class TanhActionTerminalMap(ActionTerminalMap):
    """Real-exact ``tanh`` with an observable finite-precision surrogate."""

    def __init__(self, config: TanhActionTerminalMapConfig | None = None) -> None:
        """Construct the parameter-free tanh terminal map.

        Args:
            config: Optional tanh configuration controlling only endpoint target
                preparation. Forward uses a dtype-derived nearest-interior
                surrogate only when real ``tanh`` rounds to an endpoint.

        Returns:
            ``None``; the map owns no trainable parameters or state.

        Raises:
            ValueError: If ``config`` is not a tanh configuration.
        """

        self.config = TanhActionTerminalMapConfig() if config is None else config
        if not isinstance(self.config, TanhActionTerminalMapConfig):
            raise ValueError(
                "TanhActionTerminalMap requires TanhActionTerminalMapConfig, "
                f"got {type(self.config).__name__}."
            )

    def forward(self, trajectory: torch.Tensor) -> ActionTerminalMapOutput:
        """Squash finite pre-actions into representable strict-interior values.

        Args:
            trajectory: Finite floating pre-squash actions shaped ``(B,Tp,Da)``.

        Returns:
            Bounded trajectory with the same shape, per-sample forward
            Jacobian log determinant ``(B,)``, and observable surrogate
            counts/maxima. In exact real arithmetic the map is ``tanh``. If a
            finite input rounds to ``+/-1`` in the input dtype, that element is
            represented by ``nextafter(+/-1, 0)``. Any element whose represented
            action's canonical inverse is not exactly the original floating
            value is evaluated at that canonical inverse. The process layer
            uses the count to recompute full arbitrary-action density at the
            represented point. Only float32 and float64 are accepted because
            lower-precision dtypes cannot preserve this density contract.
        """

        computation = _tanh_forward_computation(trajectory)
        return ActionTerminalMapOutput(
            trajectory=computation.trajectory,
            log_det=computation.canonical_log_det,
            numerical_surrogate_count=computation.numerical_surrogate_count,
            numerical_surrogate_max_abs_input=(
                computation.numerical_surrogate_max_abs_input
            ),
        )

    def forward_reparameterized(
        self,
        trajectory: torch.Tensor,
    ) -> ReparameterizedActionTerminalMapOutput:
        """Squash samples using the real tanh Jacobian at the original input.

        Args:
            trajectory: Finite float32/float64 pre-squash actions `(B,Tp,Da)`.

        Returns:
            Strict-interior represented actions, original-input real tanh
            log-determinants `(B,)`, and separate canonical-mismatch/endpoint
            diagnostic counts `(B,)`.
        """

        computation = _tanh_forward_computation(trajectory)
        if not bool(torch.isfinite(computation.real_forward_log_det).all()):
            raise ValueError(
                "tanh real forward log-det is not representable in the input dtype."
            )
        return ReparameterizedActionTerminalMapOutput(
            trajectory=computation.trajectory,
            real_forward_log_det=computation.real_forward_log_det,
            canonical_mismatch_count=computation.canonical_mismatch_count,
            endpoint_surrogate_count=computation.endpoint_surrogate_count,
            canonical_mismatch_max_abs_input=(
                computation.canonical_mismatch_max_abs_input
            ),
        )

    def inverse(self, trajectory: torch.Tensor) -> ActionTerminalMapOutput:
        """Recover pre-actions from strict interior normalized actions.

        Args:
            trajectory: Finite floating normalized actions shaped ``(B,Tp,Da)``;
                every element must satisfy ``-1 < action < 1``.

        Returns:
            Recovered pre-squash trajectory and per-sample inverse Jacobian
            log determinant shaped ``(B,)``.

        Raises:
            ValueError: If an action is non-finite or lies outside the strict
                open tanh image. Endpoints are rejected rather than clipped.
        """

        _validate_trajectory(trajectory)
        if bool((trajectory.abs() >= 1.0).any().item()):
            raise ValueError("tanh inverse requires every action to lie strictly inside (-1, 1).")
        pre_squash = 0.5 * (torch.log1p(trajectory) - torch.log1p(-trajectory))
        log_det = -stable_tanh_log_abs_det_jacobian(pre_squash).sum(dim=(1, 2))
        if not torch.isfinite(pre_squash).all() or not torch.isfinite(log_det).all():
            raise ValueError("tanh terminal-map inverse contains non-finite values.")
        return ActionTerminalMapOutput(trajectory=pre_squash, log_det=log_det)


def _tanh_forward_computation(trajectory: torch.Tensor) -> _TanhForwardComputation:
    """Validate and compute the shared tanh representation and density ledgers.

    Args:
        trajectory: Finite float32/float64 input ``(B,Tp,Da)``.

    Returns:
        Strict-interior action, both terminal logdets and typed diagnostics.
    """
    _validate_trajectory(trajectory)
    result = _tanh_forward_tensor(trajectory)
    _validate_trajectory(result.trajectory)
    diagnostics = (
        result.canonical_log_det,
        result.numerical_surrogate_max_abs_input,
        result.canonical_mismatch_max_abs_input,
    )
    if not all(bool(torch.isfinite(value).all()) for value in diagnostics):
        raise ValueError("tanh terminal-map diagnostics contain non-finite values.")
    return result


def _tanh_forward_tensor(trajectory: torch.Tensor) -> _TanhForwardComputation:
    """Compute tanh ledgers without host reads; the caller validates numerics.

    Args:
        trajectory: Finite float32/float64 pre-squash input `(B,Tp,Da)`.

    Returns:
        The strict-interior floating action, represented-point canonical
        log-det, original-input continuous-real log-det, and per-sample
        canonical mismatch/endpoint diagnostics.
    """

    mapped_before_replacement = torch.tanh(trajectory)
    rounded_to_endpoint = mapped_before_replacement.abs() >= 1.0
    interior_limit = torch.nextafter(trajectory.new_ones(()), trajectory.new_zeros(()))
    represented_endpoint = torch.copysign(interior_limit, trajectory)
    mapped = torch.where(rounded_to_endpoint, represented_endpoint, mapped_before_replacement)
    canonical_inverse = 0.5 * (torch.log1p(mapped) - torch.log1p(-mapped))
    canonical_mismatch = canonical_inverse != trajectory
    numerical_surrogate = rounded_to_endpoint | canonical_mismatch
    effective_pre_squash = torch.where(
        numerical_surrogate,
        canonical_inverse,
        trajectory,
    )
    canonical_log_det = stable_tanh_log_abs_det_jacobian(
        effective_pre_squash
    ).sum(dim=(1, 2))
    real_forward_log_det = stable_tanh_log_abs_det_jacobian(trajectory).sum(
        dim=(1, 2)
    )
    numerical_surrogate_count = numerical_surrogate.reshape(
        trajectory.shape[0], -1
    ).sum(dim=1)
    canonical_mismatch_count = canonical_mismatch.reshape(
        trajectory.shape[0], -1
    ).sum(dim=1)
    endpoint_surrogate_count = rounded_to_endpoint.reshape(
        trajectory.shape[0], -1
    ).sum(dim=1)
    numerical_surrogate_maximum = torch.where(
        numerical_surrogate,
        trajectory.abs(),
        trajectory.new_zeros(()),
    ).reshape(trajectory.shape[0], -1).amax(dim=1)
    canonical_mismatch_maximum = torch.where(
        canonical_mismatch,
        trajectory.abs(),
        trajectory.new_zeros(()),
    ).reshape(trajectory.shape[0], -1).amax(dim=1)
    return _TanhForwardComputation(
        trajectory=mapped,
        canonical_log_det=canonical_log_det,
        real_forward_log_det=real_forward_log_det,
        numerical_surrogate_count=numerical_surrogate_count,
        numerical_surrogate_max_abs_input=numerical_surrogate_maximum,
        canonical_mismatch_count=canonical_mismatch_count,
        endpoint_surrogate_count=endpoint_surrogate_count,
        canonical_mismatch_max_abs_input=canonical_mismatch_maximum,
    )


def build_action_terminal_map(config: ActionTerminalMapConfig) -> ActionTerminalMap:
    """Build one stateless exact terminal action map.

    Args:
        config: Identity or tanh terminal-map configuration.

    Returns:
        The parameter-free terminal-map strategy selected by ``config``.

    Raises:
        ValueError: If ``config`` is outside the finite supported union.
    """

    if isinstance(config, IdentityActionTerminalMapConfig):
        return IdentityActionTerminalMap(config)
    if isinstance(config, TanhActionTerminalMapConfig):
        return TanhActionTerminalMap(config)
    raise ValueError(f"Unsupported action terminal-map config {type(config).__name__}.")


def _validate_trajectory(trajectory: torch.Tensor) -> None:
    """Require a finite float32/float64 action tensor with positive ``(B,Tp,Da)``.

    Args:
        trajectory: Candidate normalized action trajectory.

    Returns:
        ``None`` after validating rank, dimensions, dtype, and finiteness.

    Raises:
        ValueError: If any part of the action trajectory contract is invalid.
    """

    if trajectory.ndim != 3 or any(size <= 0 for size in trajectory.shape):
        raise ValueError(
            "trajectory must have positive (B,Tp,Da) dimensions, "
            f"got {tuple(trajectory.shape)}."
        )
    if trajectory.dtype not in {torch.float32, torch.float64}:
        raise ValueError(
            "trajectory must use float32 or float64 for exact represented-action "
            f"density semantics, got {trajectory.dtype}."
        )
    if not torch.isfinite(trajectory).all():
        raise ValueError("trajectory must contain only finite values.")


__all__ = [
    "ActionTerminalMap",
    "ActionTerminalMapConfig",
    "ActionTerminalMapOutput",
    "IdentityActionTerminalMap",
    "IdentityActionTerminalMapConfig",
    "ReparameterizedActionTerminalMapOutput",
    "TanhActionTerminalMap",
    "TanhActionTerminalMapConfig",
    "build_action_terminal_map",
]
