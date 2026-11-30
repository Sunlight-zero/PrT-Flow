"""Validated CPU contracts for read-only primitive and episode diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from dp_modified.core.checkpoint_types import PolicyTransferState
from dp_modified.core.specs import ModelSpec
from dp_modified.core.types import MetadataScalar

FloatArray = npt.NDArray[np.float64]
ActionArray = npt.NDArray[np.float32]
Family = str
EvaluationSplit = Literal["eval", "train", "test"]
Reducer = Literal["sum", "episode_mean", "pooled_rms", "pooled_p95", "ratio", "last_snapshot"]
Event = Literal["reach", "contact", "grasp", "off_table", "success"]


@dataclass(frozen=True)
class DiagnosticThresholds:
    """Task-owned frozen thresholds; shared numerics consume physical units only."""

    reach_horizontal_m: float = .05
    reach_vertical_m: float = .08
    grasp_dwell_s: float = .1
    grasp_relative_displacement_m: float = .01
    off_table_clearance_m: float = .005
    off_table_dwell_s: float = .1
    gripper_dead_zone: float = .1
    stall_window_s: float = 1.
    stall_distance_improvement_m: float = .005
    stall_coverage_improvement: float = .01
    pause_speed_m_s: float = .01
    pause_speed_px_s: float = 1.
    pause_min_duration_s: float = .2
    action_direction_min_norm: float = 1e-3
    action_reversal_cosine: float = -.5
    action_variance_window_s: float = 1.
    action_saturation_bound_fraction: float = .01


class NonFiniteDiagnosticState(ValueError):
    """Only nonfinite read-only diagnostic geometry; production errors differ."""


def finite_array(value: npt.ArrayLike, shape: tuple[int, ...], name: str) -> FloatArray:
    """Copy value to finite float64 shape; return immutable CPU array.

    Args: value: Numeric input. shape: Exact dimensions. name: Error label.
    Returns: Read-only float64 array of the requested shape.
    """
    result = np.array(value, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise NonFiniteDiagnosticState(f"nonfinite diagnostic geometry: {name}")
    if result.shape != shape:
        raise ValueError(f"{name} must be finite with shape {shape}, got {result.shape}")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class MetricDefinition:
    """Versioned scalar mathematics, units, denominator and missing semantics."""

    key: str
    unit: str
    scope: str
    sample_unit: str
    reducer: Reducer
    denominator: str
    formula: str
    version: int = 1
    required_capabilities: tuple[str, ...] = ()
    missing_rule: str = "omit value; retain count and reason"


@dataclass(frozen=True)
class DiagnosticOptions:
    """Rollout family selection and local trace retention budgets."""

    preset: Literal["basic_v1", "off"] = "basic_v1"
    families: tuple[Family, ...] = ()
    trace_episodes: int = 2
    max_trace_steps: int = 500

    def __post_init__(self) -> None:
        """Validate selection and integer budgets; return None."""
        if self.preset not in {"basic_v1", "off"}:
            raise ValueError("unknown diagnostics preset")
        allowed = {"outcome", "action", "chunk", "kinematics", "progress", "contact"}
        from dp_modified.diagnostics.registry import FAMILY_REGISTRY
        for name in self.families:
            if name not in allowed:
                try:
                    FAMILY_REGISTRY.get(name)
                except KeyError as error:
                    raise ValueError("unknown diagnostic family") from error
        if len(set(self.families)) != len(self.families):
            raise ValueError("unknown or duplicate diagnostic families")
        for budget in (self.trace_episodes, self.max_trace_steps):
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
                raise ValueError("diagnostic budgets must be nonnegative integers")


@dataclass(frozen=True)
class GripperSemantics:
    """Controller gripper coordinate and polarity with hysteresis dead zone."""

    index: int
    close_positive: bool = True
    threshold: float = 0.1


@dataclass(frozen=True)
class ActionSemantics:
    """Actual controller groups/units, optional true bounds and gripper meaning."""

    groups: Mapping[str, tuple[int, ...]]
    units: Mapping[str, str]
    lower: FloatArray | None = None
    upper: FloatArray | None = None
    gripper: GripperSemantics | None = None

    def validate(self, action_dim: int) -> None:
        """Validate semantic coordinates against action_dim; return None."""
        seen: set[int] = set()
        for name, indices in self.groups.items():
            if not name or "/" in name or name not in self.units or not indices:
                raise ValueError("action groups require path-safe names, units and indices")
            for index in indices:
                if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < action_dim or index in seen:
                    raise ValueError("action group indices must be disjoint and inside Da")
                seen.add(index)
        if (self.lower is None) != (self.upper is None):
            raise ValueError("both action bounds must be supplied together")
        if self.lower is not None and self.upper is not None:
            low = finite_array(self.lower, (action_dim,), "lower")
            high = finite_array(self.upper, (action_dim,), "upper")
            if np.any(low >= high):
                raise ValueError("action lower bounds must be below upper bounds")
        if self.gripper is not None and (not 0 <= self.gripper.index < action_dim or self.gripper.threshold <= 0):
            raise ValueError("invalid gripper semantics")


@dataclass(frozen=True)
class KinematicSample:
    """World position (2/3,), optional rotation (3,3), native velocity; CPU float64."""

    position: FloatArray
    time_s: float
    position_unit: Literal["m", "px"]
    rotation: FloatArray | None = None
    linear_velocity: FloatArray | None = None

    def __post_init__(self) -> None:
        """Copy and validate physical state; return None."""
        if self.position.shape not in {(2,), (3,)} or not np.isfinite(self.time_s):
            raise ValueError("kinematic position must be 2/3 dimensional with finite time")
        object.__setattr__(self, "position", finite_array(self.position, self.position.shape, "position"))
        if self.position_unit not in {"m", "px"}:
            raise ValueError("unknown position unit")
        if self.rotation is not None:
            if self.position.shape != (3,):
                raise ValueError("2-D positions cannot declare 3-D rotation")
            rotation = finite_array(self.rotation, (3, 3), "rotation")
            if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7):
                raise ValueError("rotation must be in SO(3)")
            object.__setattr__(self, "rotation", rotation)
        if self.linear_velocity is not None:
            object.__setattr__(self, "linear_velocity", finite_array(self.linear_velocity, self.position.shape, "linear_velocity"))


@dataclass(frozen=True)
class ContactSample:
    """Target finger contacts and optional object pose in gripper frame, m/rad."""

    left_target: bool | None = None
    right_target: bool | None = None
    non_target: bool = False
    object_in_gripper_position: FloatArray | None = None
    object_in_gripper_rotation: FloatArray | None = None
    target_contact: bool | None = None

    def __post_init__(self) -> None:
        """Validate contacts and copy finite gripper-frame pose; return None."""
        for value in (self.left_target, self.right_target, self.target_contact):
            if value is not None and not isinstance(value, (bool, np.bool_)):
                raise ValueError("contact states require bool or missing")
        if not isinstance(self.non_target, (bool, np.bool_)):
            raise ValueError("non_target requires bool")
        if self.object_in_gripper_position is not None:
            object.__setattr__(self, "object_in_gripper_position", finite_array(self.object_in_gripper_position, (3,), "object_in_gripper_position"))
        if self.object_in_gripper_rotation is not None:
            rotation = finite_array(self.object_in_gripper_rotation, (3, 3), "object_in_gripper_rotation")
            if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7):
                raise ValueError("contact rotation must be in SO(3)")
            object.__setattr__(self, "object_in_gripper_rotation", rotation)


@dataclass(frozen=True)
class ProgressSample:
    """Task-owned geometry; distances m unless geometry_unit declares px."""

    eef_object_distance: float | None = None
    horizontal_distance: float | None = None
    vertical_distance: float | None = None
    orientation_error: float | None = None
    object_height: float | None = None
    clearance: float | None = None
    coverage: float | None = None
    events: tuple[Event, ...] = ()
    geometry_unit: Literal["m", "px"] = "m"

    def __post_init__(self) -> None:
        """Validate finite optional geometry, finite event union and unit; return None."""
        for value in (self.eef_object_distance, self.horizontal_distance, self.vertical_distance, self.orientation_error, self.object_height, self.clearance, self.coverage):
            if isinstance(value, (float, int, np.number)) and not np.isfinite(value):
                raise NonFiniteDiagnosticState("nonfinite diagnostic progress")
            if value is not None and (isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.number)) or not np.isfinite(value)):
                raise ValueError("progress geometry requires finite numeric scalars")
        if self.geometry_unit not in {"m", "px"} or not isinstance(self.events, tuple) or any(event not in {"reach", "contact", "grasp", "off_table", "success"} for event in self.events) or len(set(self.events)) != len(self.events):
            raise ValueError("invalid progress unit or event sequence")


@dataclass(frozen=True)
class InitialStateRecord:
    """Episode initial physical state, without invented action/reward."""

    episode_id: int
    env_id: int
    time_s: float = 0.0
    kinematics: KinematicSample | None = None
    contact: ContactSample | None = None
    progress: ProgressSample | None = None
    missing_reason: Literal["nonfinite_diagnostic_state"] | None = None
    split: EvaluationSplit = "eval"

    def __post_init__(self) -> None:
        """Validate initial identity/time and typed optional physical state; return None."""
        for identity in (self.episode_id, self.env_id):
            if isinstance(identity, bool) or not isinstance(identity, int) or identity < 0:
                raise ValueError("initial identity requires nonnegative integer")
        if self.split not in {"eval", "train", "test"}:
            raise ValueError("unknown evaluation split")
        if not np.isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("initial time requires finite nonnegative seconds")
        for value, sample_type in ((self.kinematics, KinematicSample), (self.contact, ContactSample), (self.progress, ProgressSample)):
            if value is not None and not isinstance(value, sample_type):
                raise ValueError("initial state requires typed samples")


@dataclass(frozen=True)
class PrimitiveStepRecord:
    """One executed primitive action float32 (Da,) with production outcome."""

    episode_id: int
    env_id: int
    step: int
    time_s: float
    dt_s: float
    chunk_id: int
    chunk_index: int
    action: ActionArray
    reward: float
    success: bool | None
    terminated: bool
    truncated: bool
    requested_action: ActionArray | None = None
    valid: bool = True
    kinematics: KinematicSample | None = None
    contact: ContactSample | None = None
    progress: ProgressSample | None = None
    missing_reason: Literal["nonfinite_diagnostic_state"] | None = None
    split: EvaluationSplit = "eval"

    def __post_init__(self) -> None:
        """Copy production actions and validate finite scalar identity; return None."""
        if self.step < 1 or self.chunk_index < 0 or self.dt_s <= 0 or not np.isfinite([self.time_s, self.dt_s, self.reward]).all():
            raise ValueError("invalid primitive step/time/reward")
        if self.split not in {"eval", "train", "test"} or (self.success is not None and not isinstance(self.success, (bool, np.bool_))):
            raise ValueError("invalid split or optional success")
        if self.action.ndim != 1 or not np.isfinite(self.action).all():
            raise ValueError("primitive action must be finite (Da,)")
        for name in ("action", "requested_action"):
            value = getattr(self, name)
            if value is not None:
                copied = np.array(value, dtype=np.float32, copy=True)
                if copied.ndim != 1 or copied.size == 0 or not np.isfinite(copied).all():
                    raise ValueError("requested/controller actions must be nonempty finite vectors")
                copied.setflags(write=False)
                object.__setattr__(self, name, copied)


@dataclass(frozen=True)
class EpisodeDiagnosticRecord:
    """Finite episode scalars, valid counts, missing reasons and event sequence."""

    episode_id: int
    env_id: int
    metrics: Mapping[str, float | int]
    counts: Mapping[str, int]
    missing: Mapping[str, str]
    events: tuple[tuple[Event, float], ...] = ()
    trace_selected: bool = False
    samples: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    split: EvaluationSplit = "eval"


@dataclass(frozen=True)
class FamilyEpisodeResult:
    """Finalized single-family record and definitions; raw norms live in record.samples."""

    record: EpisodeDiagnosticRecord
    definitions: tuple[MetricDefinition, ...]


@dataclass(frozen=True)
class DiagnosticArtifact:
    """Local diagnostic evidence identity and explicit upload state."""

    path: Path
    sha256: str
    bytes: int
    status: Literal["local_only", "uploaded", "upload_failed"] = "local_only"
    upload_eligible: bool = True


@dataclass(frozen=True)
class DiagnosticTensorEvidence:
    """Owner-produced immutable CPU tensors and canonical policy reconstruction.

    Tensors retain complete named shapes in the owner versioned metadata;
    policy_state/config/model_spec reconstruct a frozen candidate without its
    optimizer or trainer lifecycle. Publication belongs to the central outlet.
    """

    name: str
    tensors: Mapping[str, torch.Tensor]
    metadata: Mapping[str, MetadataScalar]
    policy_state: PolicyTransferState | None = None
    policy_config: Mapping[str, object] = field(default_factory=dict)
    model_spec: ModelSpec | None = None


@dataclass(frozen=True)
class DiagnosticReport:
    """Finite scalars plus typed episode evidence and bounded primitive traces."""

    metrics: Mapping[str, float | int]
    episodes: tuple[EpisodeDiagnosticRecord, ...] = ()
    definitions: tuple[MetricDefinition, ...] = ()
    traces: tuple[tuple[PrimitiveStepRecord, ...], ...] = ()
    artifacts: tuple[DiagnosticArtifact, ...] = ()
    trace_eligible_count: int = 0
    capabilities: tuple[str, ...] = ()
    missing_capabilities: Mapping[str, str] = field(default_factory=dict)
    protocol: Mapping[str, str | float | int] = field(default_factory=dict)
    trace_initials: tuple[InitialStateRecord, ...] = ()
    tensor_evidence: tuple[DiagnosticTensorEvidence, ...] = ()


@dataclass(frozen=True)
class DiagnosticEpisodeProgress:
    """Completed episode plus a lazy aggregate; no filesystem or logger ownership.

    episode contains finite scalar metrics, counts, missing reasons and primitive
    norm samples. Keys retain their unqualified names; episode.split owns their
    namespace. definitions describes those keys. trace holds at most the configured
    number of CPU primitive records, with its initial state, or is empty.
    snapshot returns a fresh cumulative report using the final-result reducers;
    consumers must call it synchronously, while this evaluation owns its state.
    """

    episode: EpisodeDiagnosticRecord
    definitions: tuple[MetricDefinition, ...]
    trace: tuple[PrimitiveStepRecord, ...]
    initial: InitialStateRecord | None
    snapshot: Callable[[], DiagnosticReport]
