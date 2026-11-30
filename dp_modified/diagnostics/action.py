"""Task-independent temporal diagnostics for sampled action trajectories."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import torch

from dp_modified.policy.protocols import BinaryActionMetricCodecSpec

from dp_modified.core.temporal_spectral import orthonormal_dct_matrix
from dp_modified.core.tensor_checks import require_action_trajectory, require_same_shape
from dp_modified.core.types import MetricValue


def trajectory_smoothness_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    prefix: str,
    ratio_epsilon: float = 1.0e-12,
    action_groups: Mapping[str, tuple[int, ...]] | None = None,
) -> dict[str, MetricValue]:
    """Compare generated and target temporal variation on aligned actions.

    Args:
        prediction: Generated floating actions shaped ``(B,Tp,Da)``.
        target: Dataset target actions with exactly the same shape and units.
        prefix: Stable logging namespace such as ``"val"`` or ``"eval"``.
        ratio_epsilon: Positive lower bound for target-valued denominators.
        action_groups: Optional semantic group names mapped to ordered action
            indices. Each group receives the same temporal metrics without
            replacing the full-action series.

    Returns:
        Numeric prediction, target, and prediction/target ratio metrics for
        first-, second-, and third-order temporal-difference MSE, plus the DCT
        high-half power fraction. Difference orders unavailable at a short
        horizon produce finite zeros instead of missing or NaN series.

    Raises:
        ValueError: If tensors, prefix, or ratio epsilon violate the contract.
    """

    require_action_trajectory(prediction, "prediction")
    require_action_trajectory(target, "target")
    require_same_shape(prediction, target, "prediction", "target")
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise ValueError("prediction and target must use floating dtypes.")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("prediction and target must contain only finite values.")
    if not prefix or "/" in prefix:
        raise ValueError(f"metric prefix must be a non-empty namespace without '/', got {prefix!r}.")
    if ratio_epsilon <= 0.0:
        raise ValueError(f"ratio_epsilon must be positive, got {ratio_epsilon}.")

    metrics = _trajectory_metric_values(
        prediction,
        target,
        prefix=prefix,
        group=None,
        ratio_epsilon=ratio_epsilon,
    )
    if action_groups is None:
        return metrics
    for group, indices in action_groups.items():
        if not group or "/" in group:
            raise ValueError(f"action metric group must be a non-empty path component, got {group!r}.")
        if not indices or len(set(indices)) != len(indices) or any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= prediction.shape[2]
            for index in indices
        ):
            raise ValueError(
                f"action metric group {group!r} must contain unique indices inside Da."
            )
        metrics.update(
            _trajectory_metric_values(
                prediction[..., indices],
                target[..., indices],
                prefix=prefix,
                group=group,
                ratio_epsilon=ratio_epsilon,
            )
        )
    return metrics


def _trajectory_metric_values(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    prefix: str,
    group: str | None,
    ratio_epsilon: float,
) -> dict[str, MetricValue]:
    """Compute one full-action or selected-group metric family.

    Args:
        prediction: Validated generated actions `(B,Tp,Dselected)`.
        target: Same-shaped target actions.
        prefix: Stable top-level metric namespace.
        group: Optional semantic action-group path component.
        ratio_epsilon: Positive denominator floor.

    Returns:
        Numeric temporal-difference and high-frequency metric mapping.
    """

    name_prefix = prefix if group is None else f"{prefix}/{group}"
    metrics: dict[str, MetricValue] = {}
    labels = ("first", "second", "third")
    for order, label in enumerate(labels, start=1):
        prediction_mse = _difference_mse(prediction, order)
        target_mse = _difference_mse(target, order)
        metrics[f"{name_prefix}/prediction_{label}_difference_mse"] = prediction_mse
        metrics[f"{name_prefix}/target_{label}_difference_mse"] = target_mse
        metrics[f"{name_prefix}/{label}_difference_mse_ratio"] = _safe_tensor_ratio(
            prediction_mse,
            target_mse,
            epsilon=ratio_epsilon,
        )

    prediction_high = _high_frequency_power_fraction(prediction)
    target_high = _high_frequency_power_fraction(target)
    metrics[f"{name_prefix}/prediction_high_frequency_dct_power_fraction"] = prediction_high
    metrics[f"{name_prefix}/target_high_frequency_dct_power_fraction"] = target_high
    metrics[f"{name_prefix}/high_frequency_dct_power_fraction_ratio"] = _safe_tensor_ratio(
        prediction_high,
        target_high,
        epsilon=ratio_epsilon,
    )
    return metrics


def _difference_mse(trajectory: torch.Tensor, order: int) -> torch.Tensor:
    """Return mean squared temporal difference or zero when unavailable.

    Args:
        trajectory: Validated floating actions shaped ``(B,Tp,Da)``.
        order: Positive forward-difference order.

    Returns:
        Scalar tensor on the trajectory dtype/device.
    """

    if trajectory.shape[1] <= order:
        return trajectory.new_zeros(())
    return torch.diff(trajectory, n=order, dim=1).square().mean()


def _high_frequency_power_fraction(trajectory: torch.Tensor) -> torch.Tensor:
    """Return DCT power fraction in modes ``k >= Tp//2`` excluding Tp=1.

    Args:
        trajectory: Validated floating actions shaped ``(B,Tp,Da)``.

    Returns:
        Finite scalar fraction in ``[0,1]``. A single-token or all-zero
        trajectory returns zero because it has no measurable high frequency.
    """

    horizon = trajectory.shape[1]
    if horizon == 1:
        return trajectory.new_zeros(())
    dct = orthonormal_dct_matrix(horizon, device=trajectory.device, dtype=trajectory.dtype)
    coefficients = torch.einsum("kn,bnd->bkd", dct, trajectory)
    power = coefficients.square()
    high_power = power[:, horizon // 2 :, :].sum()
    total_power = power.sum()
    if bool((total_power <= 0.0).item()):
        return trajectory.new_zeros(())
    return high_power / total_power


def _safe_tensor_ratio(
    numerator: torch.Tensor,
    denominator: torch.Tensor,
    *,
    epsilon: float,
) -> torch.Tensor:
    """Return a finite scalar ratio using an explicit denominator floor.

    Args:
        numerator: Finite non-negative scalar tensor.
        denominator: Finite non-negative scalar tensor.
        epsilon: Positive denominator floor.

    Returns:
        Scalar tensor ``numerator / max(denominator, epsilon)``.
    """

    floor = denominator.new_tensor(epsilon)
    return numerator / torch.maximum(denominator, floor)


class ActionDeltaAccumulator:
    """Accumulate executed-action deltas without joining separate episodes."""

    def __init__(
        self,
        action_dim: int,
        *,
        binary_metric_codec_spec: BinaryActionMetricCodecSpec | None = None,
    ) -> None:
        """Initialize zero finite statistics for one Robomimic action width.

        Args:
            action_dim: Positive normalized action width. Dimensions ``0:6``
                are pose and dimension ``6`` is gripper when present.
            binary_metric_codec_spec: Optional task-neutral policy codec. If
                absent, 7-D Robomimic actions use the established dimension-6
                `-1/+1` endpoint semantics; narrower actions have no binary
                metric coordinates.

        Returns:
            ``None`` after creating separate internal/boundary accumulators.
        """

        if action_dim <= 0:
            raise ValueError("action_dim must be positive for action-delta metrics.")
        if binary_metric_codec_spec is None and action_dim > 6:
            binary_metric_codec_spec = BinaryActionMetricCodecSpec(
                action_indices=(6,),
                negative_value=-1.0,
                positive_value=1.0,
                endpoint_tolerance=1.0e-6,
            )
        if (
            binary_metric_codec_spec is not None
            and max(binary_metric_codec_spec.action_indices) >= action_dim
        ):
            raise ValueError("binary metric action index exceeds action-delta width.")
        self.action_dim = action_dim
        self.binary_metric_codec_spec = binary_metric_codec_spec
        binary_indices = (
            ()
            if binary_metric_codec_spec is None
            else binary_metric_codec_spec.action_indices
        )
        self.binary_action_indices = binary_indices
        binary_index_set = set(binary_indices)
        self.continuous_action_indices = tuple(
            index for index in range(action_dim) if index not in binary_index_set
        )
        self._deltas: dict[str, list[npt.NDArray[np.float64]]] = {
            "chunk_internal": [],
            "chunk_boundary": [],
        }
        self._gripper_switches = {"chunk_internal": 0, "chunk_boundary": 0}
        self._gripper_non_endpoint_count = 0

    def add_executed_action(
        self,
        action: npt.NDArray[np.float64],
        *,
        previous_action: npt.NDArray[np.float64] | None,
        starts_chunk: bool,
    ) -> npt.NDArray[np.float64]:
        """Record one executed action relative to the episode-local predecessor.

        Args:
            action: Finite action shaped ``(Da,)``.
            previous_action: Previous executed action in this same episode, or
                ``None`` for the episode's first action.
            starts_chunk: Whether this action is the first executed member of a
                new policy prediction chunk.

        Returns:
            A detached copy suitable as the next predecessor.
        """

        current = np.asarray(action, dtype=np.float64)
        if current.shape != (self.action_dim,) or not np.isfinite(current).all():
            raise ValueError(
                "executed action delta input must be finite with shape "
                f"{(self.action_dim,)}, got {current.shape}."
            )
        if previous_action is not None:
            previous = np.asarray(previous_action, dtype=np.float64)
            if previous.shape != current.shape or not np.isfinite(previous).all():
                raise ValueError("previous executed action violates the action-delta contract.")
            kind = "chunk_boundary" if starts_chunk else "chunk_internal"
            self._deltas[kind].append(current - previous)
            previous_endpoint = self._binary_endpoint_labels(previous)
            current_endpoint = self._binary_endpoint_labels(current)
            if previous_endpoint is not None and current_endpoint is not None:
                self._gripper_switches[kind] += sum(
                    int(previous_label != current_label)
                    for previous_label, current_label in zip(
                        previous_endpoint,
                        current_endpoint,
                        strict=True,
                    )
                )
        if (
            self.binary_metric_codec_spec is not None
            and self._binary_endpoint_labels(current) is None
        ):
            self._gripper_non_endpoint_count += 1
        return current.copy()

    def add_executed_chunk(
        self,
        actions: npt.NDArray[np.float64],
        *,
        previous_action: npt.NDArray[np.float64] | None,
    ) -> npt.NDArray[np.float64] | None:
        """Record one actually executed prefix from a source-vector chunk.

        Args:
            actions: Finite executed prefix shaped ``(N,Da)``; ``N`` may be
                zero when a third-party wrapper reports no raw transition.
            previous_action: Episode-local predecessor for the first action.

        Returns:
            The final executed action, or the unchanged predecessor for an
            empty prefix. Callers clear it when the source wrapper reports an
            episode reset.
        """

        values = np.asarray(actions, dtype=np.float64)
        if values.ndim != 2 or values.shape[1:] != (self.action_dim,) or not np.isfinite(values).all():
            raise ValueError(
                "executed action chunk must be finite with shape "
                f"(N,{self.action_dim}), got {values.shape}."
            )
        current_previous = previous_action
        for index, action in enumerate(values):
            current_previous = self.add_executed_action(
                action,
                previous_action=current_previous,
                starts_chunk=index == 0,
            )
        return current_previous

    def metrics(self) -> dict[str, float | int]:
        """Return finite all-action, pose, and gripper delta summaries.

        Returns:
            Stable ``eval/*`` numeric metrics for chunk-internal and
            chunk-boundary transitions. Missing transition classes produce
            zero counts and zero-valued means rather than NaNs.
        """

        metrics: dict[str, float | int] = {}
        for kind, rows in self._deltas.items():
            values = (
                np.stack(rows, axis=0)
                if rows
                else np.empty((0, self.action_dim), dtype=np.float64)
            )
            metrics[f"eval/{kind}_delta_count"] = int(values.shape[0])
            for label, selected in (
                ("action", values),
                ("pose", values[:, self.continuous_action_indices]),
                ("gripper", values[:, self.binary_action_indices]),
            ):
                if selected.size == 0:
                    mse = 0.0
                    abs_mean = 0.0
                else:
                    mse = float(np.mean(np.square(selected)))
                    abs_mean = float(np.mean(np.abs(selected)))
                metrics[f"eval/{label}_{kind}_delta_mse"] = mse
                metrics[f"eval/{label}_{kind}_delta_abs_mean"] = abs_mean
        internal_switches = self._gripper_switches["chunk_internal"]
        boundary_switches = self._gripper_switches["chunk_boundary"]
        metrics["eval/gripper_switch_count"] = internal_switches + boundary_switches
        metrics["eval/gripper_internal_switch_count"] = internal_switches
        metrics["eval/gripper_boundary_switch_count"] = boundary_switches
        metrics["eval/gripper_non_endpoint_count"] = self._gripper_non_endpoint_count
        return metrics

    def _binary_endpoint_labels(
        self,
        action: npt.NDArray[np.float64],
    ) -> tuple[int, ...] | None:
        """Return endpoint labels for one action, or ``None`` if any is invalid.

        Args:
            action: Validated finite full action vector `(Da,)`.

        Returns:
            Ordered zero/one labels for every configured binary coordinate,
            an empty tuple when no binary metric codec exists, or ``None`` if
            any coordinate does not match exactly one endpoint.
        """

        spec = self.binary_metric_codec_spec
        if spec is None:
            return ()
        labels: list[int] = []
        for index in spec.action_indices:
            value = float(action[index])
            negative = abs(value - spec.negative_value) <= spec.endpoint_tolerance
            positive = abs(value - spec.positive_value) <= spec.endpoint_tolerance
            if negative == positive:
                return None
            labels.append(0 if negative else 1)
        return tuple(labels)
