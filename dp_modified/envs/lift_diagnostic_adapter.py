"""Read-only Robosuite Lift adapter; dynamic simulator access stays private here."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from dp_modified.diagnostics.types import ActionArray, ActionSemantics, ContactSample, DiagnosticThresholds, Event, FloatArray, GripperSemantics, KinematicSample, ProgressSample
from dp_modified.envs.diagnostic_adapters import ActionOnlyAdapter, DiagnosticAdapter, DiagnosticState
from dp_modified.diagnostics.kinematics import rotation_velocity


@dataclass
class RobomimicDiagnosticSource:
    """Private third-party boundary for already transformed image controller actions."""

    raw_env: Any
    diagnostic_last_action: ActionArray

    def adapter(self) -> DiagnosticAdapter:
        """Return existing state capability owned by raw_env; no production calls."""
        inner = getattr(self.raw_env, "env", None)
        if inner is not None and hasattr(inner, "cube_body_id") and hasattr(inner, "cube"):
            return LiftDiagnosticAdapter(self)
        return ActionOnlyAdapter(self.diagnostic_last_action.size, 1 / float(getattr(inner, "control_freq", 20)), actual_action_reader=lambda: self.diagnostic_last_action, transform_id="robomimic.image.rotation6d_to_axisangle_or_identity")


class LiftDiagnosticAdapter:
    """Resolve named Lift body/finger geometries and sample control-rate facts."""

    capabilities: tuple[str, ...] = ("outcome", "action", "chunk", "kinematics", "progress", "contact")

    def __init__(self, env: Any) -> None:
        """Bind validated owned wrapper env; return read-only resolved adapter."""
        self._wrapper = env
        self._env = env.raw_env.env
        inner = self._env
        if not hasattr(inner, "cube") or not hasattr(inner, "cube_body_id"):
            raise ValueError("Lift diagnostic adapter requires actual Lift cube state")
        self.dt_s = 1.0 / float(inner.control_freq)
        self._site_id = int(inner.robots[0].eef_site_id)
        model = inner.sim.model
        self._target = {int(model.geom_name2id(name)) for name in inner.cube.contact_geoms}
        gripper = inner.robots[0].gripper
        self._left = {int(model.geom_name2id(name)) for name in gripper.important_geoms["left_fingerpad"]}
        self._right = {int(model.geom_name2id(name)) for name in gripper.important_geoms["right_fingerpad"]}
        if min(self._target | self._left | self._right) < 0:
            raise ValueError("Lift diagnostic named contact geometries failed to resolve")
        low, high = inner.action_spec
        self.semantics = ActionSemantics({"translation": (0, 1, 2), "rotation": (3, 4, 5), "gripper": (6,)}, {"translation": "controller", "rotation": "controller", "gripper": "controller"}, np.asarray(low, np.float64), np.asarray(high, np.float64), GripperSemantics(6))
        self.protocol: Mapping[str, str | float | int] = {"controller_action_dim": 7, "controller_action_unit": "controller", "action_transform_id": type(getattr(env, "transform", None)).__name__ if hasattr(env, "transform") else "robomimic.image.rotation6d_to_axisangle_or_identity", "reach_horizontal_m": .05, "reach_vertical_m": .08, "grasp_dwell_s": .1, "grasp_relative_displacement_m": .01, "off_table_clearance_m": .005, "off_table_dwell_s": .1, "gripper_close_positive": 1, "gripper_dead_zone": .1, "orientation_semantics": "gripper-object angle modulo exact rectangular-box pi-axis symmetries; no native orientation target", "non_target_geometries": "fingerpad contacts excluding target cube and both fingerpad groups; includes table/other geometries", "contact_sampling": "control_rate_snapshot", "clearance": "world lowest oriented-box corner minus table_offset.z"}
        self.reset()
        self.configure_thresholds(DiagnosticThresholds())

    def configure_thresholds(self, thresholds: DiagnosticThresholds) -> None:
        """Set task-owned thresholds before initial sample; return None."""
        self.thresholds = thresholds
        self.protocol = {**self.protocol, **asdict(thresholds)}

    def reset(self) -> None:
        """Clear diagnostic-only dwell windows after actual reset; return None."""
        self._bilateral_start: float | None = None
        self._bilateral_origin: FloatArray | None = None
        self._off_table_start: float | None = None
        self._initial_height: float | None = None
        self._grasp_window: list[tuple[float, FloatArray]] = []

    def actual_action(self, requested_action: ActionArray) -> ActionArray:
        """Return the actual already transformed controller action (Da,)."""
        return np.array(self._wrapper.diagnostic_last_action, dtype=np.float32, copy=True)

    def sample(self, time_s: float, info: Mapping[str, object]) -> DiagnosticState:
        """Read pose/contact at time_s using existing info; return m/rad world state."""
        inner = self._env
        data = inner.sim.data
        position = np.array(data.site_xpos[self._site_id], dtype=np.float64, copy=True)
        rotation = np.array(data.site_xmat[self._site_id], dtype=np.float64, copy=True).reshape(3, 3)
        obj = np.array(data.body_xpos[int(inner.cube_body_id)], dtype=np.float64, copy=True)
        obj_rotation = np.array(data.body_xmat[int(inner.cube_body_id)], dtype=np.float64, copy=True).reshape(3, 3)
        if not all(np.isfinite(value).all() for value in (position, rotation, obj, obj_rotation)):
            from dp_modified.diagnostics.types import NonFiniteDiagnosticState
            raise NonFiniteDiagnosticState("nonfinite Lift read-only pose")
        relative = rotation.T @ (obj - position)
        relative_rotation = rotation.T @ obj_rotation
        left = right = non_target = False
        fingers = self._left | self._right
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            a, b = int(contact.geom1), int(contact.geom2)
            left = left or (a in self._left and b in self._target) or (b in self._left and a in self._target)
            right = right or (a in self._right and b in self._target) or (b in self._right and a in self._target)
            non_target = non_target or (a in fingers and b not in fingers | self._target) or (b in fingers and a not in fingers | self._target)
        if left and right:
            if self._bilateral_start is None:
                self._bilateral_start = time_s
                self._bilateral_origin = relative.copy()
            self._grasp_window.append((time_s, relative.copy()))
            self._grasp_window = [(time, value) for time, value in self._grasp_window if time_s - time <= self.thresholds.grasp_dwell_s + 1e-9]
        else:
            self._bilateral_start = None
            self._bilateral_origin = None
            self._grasp_window = []
        grasp = self._bilateral_start is not None and time_s - self._bilateral_start >= self.thresholds.grasp_dwell_s - 1e-9 and all(np.linalg.norm(a - b) <= self.thresholds.grasp_relative_displacement_m for _, a in self._grasp_window for _, b in self._grasp_window)
        half_sizes = np.asarray(inner.cube.size, dtype=np.float64)
        clearance = float(obj[2] - np.sum(np.abs(obj_rotation[2]) * half_sizes) - np.asarray(inner.table_offset)[2])
        if clearance >= self.thresholds.off_table_clearance_m:
            if self._off_table_start is None:
                self._off_table_start = time_s
        else:
            self._off_table_start = None
        off_table = self._off_table_start is not None and time_s - self._off_table_start >= self.thresholds.off_table_dwell_s - 1e-9
        delta = position - obj
        horizontal = float(np.linalg.norm(delta[:2]))
        vertical = float(delta[2])
        if self._initial_height is None:
            self._initial_height = float(obj[2])
        events: list[Event] = []
        if horizontal <= self.thresholds.reach_horizontal_m and abs(vertical) <= self.thresholds.reach_vertical_m:
            events.append("reach")
        if left or right:
            events.append("contact")
        if grasp:
            events.append("grasp")
        if off_table:
            events.append("off_table")
        if bool(info.get("success", False)):
            events.append("success")
        symmetries = (np.eye(3), np.diag([1., -1., -1.]), np.diag([-1., 1., -1.]), np.diag([-1., -1., 1.]))
        orientation = min(float(np.linalg.norm(rotation_velocity(np.asarray(relative_rotation @ symmetry, dtype=np.float64), np.eye(3), 1.0))) for symmetry in symmetries)
        return DiagnosticState(KinematicSample(position, time_s, "m", rotation), ContactSample(left, right, non_target, relative, relative_rotation), ProgressSample(float(np.linalg.norm(delta)), horizontal, vertical, orientation_error=orientation, object_height=float(obj[2]) - self._initial_height, clearance=clearance, events=tuple(events)))
