"""Task-owned state sampling interface; shared diagnostics never access simulators."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from dp_modified.diagnostics.types import ActionArray, ActionSemantics, ContactSample, DiagnosticThresholds, InitialStateRecord, KinematicSample, PrimitiveStepRecord, ProgressSample


@dataclass(frozen=True)
class DiagnosticState:
    """Optional finite physical capabilities at one actual control boundary."""

    kinematics: KinematicSample | None = None
    contact: ContactSample | None = None
    progress: ProgressSample | None = None


@runtime_checkable
class DiagnosticAdapter(Protocol):
    """Task-owned, read-only actual-controller/state capability."""

    dt_s: float
    semantics: ActionSemantics
    capabilities: tuple[str, ...]
    protocol: Mapping[str, str | float | int]

    def sample(self, time_s: float, info: Mapping[str, object]) -> DiagnosticState:
        """Read existing state at time_s using existing info; return typed state."""
        ...

    def actual_action(self, requested_action: ActionArray) -> ActionArray:
        """Return previously computed actual controller action, float32 (Da,)."""
        ...

    def reset(self) -> None:
        """Clear diagnostic-only threshold duration state; return None."""
        ...

    def configure_thresholds(self, thresholds: DiagnosticThresholds) -> None:
        """Freeze task-owned thresholds before sampling; return None."""
        ...


@runtime_checkable
class DiagnosticAdapterProvider(Protocol):
    """Environment-owned optional adapter creation, without shared task dispatch."""

    def make_diagnostic_adapter(self) -> DiagnosticAdapter:
        """Return actual controller/state adapter for this environment."""
        ...


def adapter_for_environment(env: object, action_dim: int, *, fallback_dt_s: float) -> DiagnosticAdapter:
    """Obtain owned adapter or explicit action-only capability.

    Args: env: Existing environment. action_dim: Da. fallback_dt_s: Owned dt.
    Returns: Validated read-only adapter; no reset/step or policy forward.
    """
    if isinstance(env, DiagnosticAdapterProvider):
        return env.make_diagnostic_adapter()
    return ActionOnlyAdapter(action_dim, fallback_dt_s)


class PrimitiveSampler:
    """Produce typed records without changing policy calls or production outcomes."""

    def __init__(self, adapter: DiagnosticAdapter, episode_id: int, env_id: int = 0) -> None:
        """Set adapter and unique identity; return sampler with zero primitive count."""
        self.adapter = adapter
        self.episode_id = episode_id
        self.env_id = env_id
        self.step = 0

    def initial(self) -> InitialStateRecord:
        """Reset adapter after environment reset and sample initial state."""
        self.adapter.reset()
        self.step = 0
        from dp_modified.diagnostics.types import NonFiniteDiagnosticState
        try:
            state = self.adapter.sample(0.0, {})
        except NonFiniteDiagnosticState:
            return InitialStateRecord(self.episode_id, self.env_id, missing_reason="nonfinite_diagnostic_state")
        return InitialStateRecord(self.episode_id, self.env_id, 0.0, state.kinematics, state.contact, state.progress)

    def after_step(self, requested_action: ActionArray, *, chunk_id: int, chunk_index: int, reward: float, success: bool | None, terminated: bool, truncated: bool, info: Mapping[str, object]) -> PrimitiveStepRecord:
        """Sample actual step outcome, requested action (Da,), chunk coordinates.

        Returns: Copied float32 action and optional physical records before reset.
        """
        self.step += 1
        time_s = self.step * self.adapter.dt_s
        from dp_modified.diagnostics.types import NonFiniteDiagnosticState
        missing_reason: Literal["nonfinite_diagnostic_state"] | None = None
        try:
            state = self.adapter.sample(time_s, info)
        except NonFiniteDiagnosticState:
            state = DiagnosticState()
            missing_reason = "nonfinite_diagnostic_state"
        return PrimitiveStepRecord(self.episode_id, self.env_id, self.step, time_s, self.adapter.dt_s, chunk_id, chunk_index, self.adapter.actual_action(requested_action), reward, success, terminated, truncated, np.array(requested_action, dtype=np.float32, copy=True), kinematics=state.kinematics, contact=state.contact, progress=state.progress, missing_reason=missing_reason)


class ActionOnlyAdapter:
    """Explicit public action/outcome capability when physical state is unavailable."""

    capabilities: tuple[str, ...] = ("outcome", "action", "chunk")

    def __init__(self, action_dim: int, dt_s: float, *, unit: str = "controller", actual_action_reader: Callable[[], ActionArray] | None = None, transform_id: str = "identity") -> None:
        """Set action_dim/dt_s/unit; return fallback with unknown true bounds."""
        if action_dim <= 0 or dt_s <= 0:
            raise ValueError("diagnostic adapter requires positive Da and dt")
        self.dt_s = dt_s
        self._actual_action_reader = actual_action_reader
        self.semantics = ActionSemantics({"all": tuple(range(action_dim))}, {"all": unit})
        self.protocol: Mapping[str, str | float | int] = {"controller_action_dim": action_dim, "controller_action_unit": unit, "action_transform_id": transform_id, "physical_state": "unsupported_capability"}

    def sample(self, time_s: float, info: Mapping[str, object]) -> DiagnosticState:
        """Return no unavailable physical state; time_s/info are existing boundary facts."""
        return DiagnosticState()

    def configure_thresholds(self, thresholds: DiagnosticThresholds) -> None:
        """Fallback has no physical thresholds; return None."""
        return None

    def actual_action(self, requested_action: ActionArray) -> ActionArray:
        """Return copied requested controller action float32 (Da,)."""
        return self._actual_action_reader().copy() if self._actual_action_reader is not None else requested_action.copy()

    def reset(self) -> None:
        """No physical history to clear; return None."""
        return None
