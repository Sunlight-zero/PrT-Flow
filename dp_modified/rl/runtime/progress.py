"""Pure lifecycle coordinates and persisted progress parsing."""

from __future__ import annotations

from collections.abc import Mapping

from dp_modified.rl.contracts.types import RLProgress


def next_due(progress: int, cadence: int, start_step: int = 0) -> int | None:
    """Return the next cadence boundary, optionally gated by a start step.

    Args:
        progress: Current absolute lifecycle coordinate.
        cadence: Positive spacing between ordinary service events, or zero
            to disable the service.
        start_step: Earliest coordinate at which the service may run. The
            returned coordinate remains on the existing cadence grid.

    Returns:
        First cadence boundary strictly greater than ``progress`` and at
        least ``start_step``, or ``None`` when cadence is disabled.
    """

    if cadence <= 0:
        return None
    first_allowed_boundary = ((start_step + cadence - 1) // cadence) * cadence
    return max(first_allowed_boundary, (progress // cadence + 1) * cadence)



def resume_due(saved: object, progress: int, cadence: int, start_step: int = 0) -> int | None:
    """Restore a future cadence while preserving an optional start gate.

    Args:
        saved: Serialized next-service coordinate, if present.
        progress: Restored absolute lifecycle coordinate.
        cadence: Configured service cadence, or zero to disable it.
        start_step: Earliest allowed service coordinate.

    Returns:
        A valid future saved coordinate at or after ``start_step``, or the
        next configured cadence boundary derived from ``progress``.
    """

    if cadence <= 0:
        return None
    if (
        isinstance(saved, int)
        and not isinstance(saved, bool)
        and saved > progress
        and saved >= start_step
    ):
        return saved
    return next_due(progress, cadence, start_step)



def parse_progress(value: Mapping[str, object]) -> RLProgress:
    """Parse persisted lifecycle counters without deriving values from metrics.

    Args:
        value: Checkpoint progress fields with nonnegative integer counters and
            a non-empty stage string, matching RLProgress field names.
    Returns:
        Fully validated committed progress; boolean counters are rejected.
    """

    names = ("run_steps", "env_steps", "update_steps", "collected_batches", "stage_steps", "learner_updates", "decision_transitions", "collection_rounds")
    parsed: dict[str, int] = {}
    for name in names:
        item = value.get(name)
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise ValueError(f"runtime progress {name!r} must be a non-negative integer.")
        parsed[name] = item
    stage = value.get("stage")
    if not isinstance(stage, str) or not stage:
        raise ValueError("runtime progress stage must be a non-empty string.")
    return RLProgress(stage=stage, **parsed)
