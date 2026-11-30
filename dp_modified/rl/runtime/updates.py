"""Pending learner updates with explicit counts and a shared commit coordinate."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from dp_modified.diagnostics.types import DiagnosticReport
from dp_modified.rl.contracts.types import MetricValue, RLUpdateResult


RESERVED_METRICS = frozenset({
    "train/run_steps", "train/env_steps", "train/update_steps", "train/collected_batches",
    "train/stage_steps", "train/learner_updates", "train/decision_transitions", "train/collection_rounds",
    "train/episodes_completed", "train/episodes_success_defined", "train/episodes_successful",
    "train/episodes_discarded", "train/episode_return", "train/episode_length", "train/episode_success_rate",
    "system/fit_elapsed_seconds",
})


@dataclass(frozen=True)
class PendingUpdate:
    """Scalar measurements and counts; tensor shapes are () or (1, ..., 1)."""

    metrics: Mapping[str, MetricValue]
    optimizer_steps: int
    learner_steps: int
    diagnostics: DiagnosticReport | None


class PendingUpdateLedger:
    """Own updates until the host commits their common lifecycle coordinate."""

    def __init__(self) -> None:
        """Initialize an empty ledger.

        Returns:
            None.
        """
        self._records: list[PendingUpdate] = []
        self._coordinate: tuple[int, str, int] | None = None

    @property
    def records(self) -> Sequence[PendingUpdate]:
        """Return pending snapshots in execution order, without copying tensors."""
        return self._records

    @property
    def optimizer_steps(self) -> int:
        """Return the total committed optimizer calls represented by pending updates."""
        return sum(item.optimizer_steps for item in self._records)

    @property
    def learner_steps(self) -> int:
        """Return the total completed learner units represented by pending updates."""
        return sum(item.learner_steps for item in self._records)

    def record(self, result: RLUpdateResult, *, committed_run_step: int,
               run_step: int, stage: str, stage_step: int) -> None:
        """Validate and snapshot one result before any state or log is committed.

        Args:
            result: Numeric scalar metrics, positive counts, and optional diagnostics.
                Tensors have a real, non-bool dtype and shape () or (1, ..., 1).
            committed_run_step: Latest fully committed lifecycle step.
            run_step: Future lifecycle step shared by all pending updates.
            stage: Non-empty algorithm stage label.
            stage_step: Positive step within that stage.
        Returns:
            None. Invalid input leaves both records and coordinate unchanged.
        """
        if not isinstance(result, RLUpdateResult):
            raise TypeError("record_update expects RLUpdateResult.")
        if run_step <= committed_run_step or stage_step <= 0 or not stage:
            raise ValueError("record_update coordinate must be a positive future run/stage step.")
        optimizer_steps = result.optimizer_steps
        if not isinstance(optimizer_steps, int) or isinstance(optimizer_steps, bool) or optimizer_steps <= 0:
            raise ValueError("record_update optimizer_steps must be positive.")
        if not isinstance(result.learner_steps, int) or isinstance(result.learner_steps, bool) or result.learner_steps <= 0:
            raise ValueError("record_update learner_steps must be positive.")
        coordinate = (int(run_step), str(stage), int(stage_step))
        if self._coordinate is not None and coordinate != self._coordinate:
            raise ValueError("all updates before one safe commit must share run_step/stage/stage_step.")
        metrics = dict(result.metrics)
        for key, value in metrics.items():
            if not isinstance(key, str) or not key:
                raise ValueError("RL metric keys must be non-empty strings.")
            if key in RESERVED_METRICS:
                raise ValueError(f"RL metric {key!r} is reserved for typed host progress.")
            if isinstance(value, torch.Tensor):
                if value.dtype == torch.bool or value.is_complex() or value.numel() != 1 or not bool(torch.isfinite(value.detach().float()).all().item()):
                    raise FloatingPointError(f"RL metric {key!r} must be one finite scalar tensor.")
            elif isinstance(value, float) and not math.isfinite(value):
                raise FloatingPointError(f"RL metric {key!r} is non-finite.")
            elif not isinstance(value, (float, int)) or isinstance(value, bool):
                raise TypeError(f"RL metric {key!r} has unsupported type {type(value).__name__}.")
        self._coordinate = coordinate
        self._records.append(PendingUpdate(metrics, optimizer_steps, result.learner_steps, result.diagnostics))

    def validate_commit(self, run_step: int, stage: str, stage_step: int) -> None:
        """Require a commit to match the recorded coordinate, if any.

        Args:
            run_step: Proposed lifecycle coordinate.
            stage: Proposed stage label.
            stage_step: Proposed stage coordinate.
        Returns:
            None; raises ValueError on mismatch without discarding pending updates.
        """
        if self._coordinate is not None and self._coordinate != (run_step, stage, stage_step):
            raise ValueError("safe commit coordinate does not match recorded optimizer updates.")

    def clear(self) -> None:
        """Release snapshots and coordinate after successful commit publication.

        Returns:
            None.
        """
        self._records.clear()
        self._coordinate = None
