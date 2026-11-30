"""Durable partial evaluation evidence, separate from final metric publication."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
import os
from pathlib import Path
import time
from typing import Literal

from dp_modified.core.types import EvalResult, ProgressUpdate
from dp_modified.diagnostics.types import DiagnosticReport, EvaluationSplit, MetricDefinition
from dp_modified.eval.base import EvaluationRunner, ProgressCallback
from dp_modified.policy.protocols import EvaluationPolicy
from dp_modified.training.diagnostic_publication import _json_text, _production_provenance, _raw_json
from dp_modified.training.logging_types import LoggingCoordinates

ProgressStatus = Literal["running", "completed", "interrupted", "failed"]


def _atomic_json(path: Path, value: object) -> None:
    """Replace one finite JSON snapshot without exposing a partially written file.

    Args: path: Owned snapshot filename. value: JSON-compatible finite payload.
    Returns: None after flushing the temporary file and atomically replacing path.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(_json_text(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


class EvaluationProgressWriter:
    """Persist completed episodes immediately and throttle cumulative reductions.

    All output belongs to a unique run/evaluation-progress directory. A partial
    snapshot never enters the final metric logger, checkpoint selection or W&B
    evaluation series. Completed diagnostic records are recoverable after abrupt
    termination; an in-flight episode and simulator state are not checkpoints.
    """

    def __init__(self, run_dir: Path, coordinates: LoggingCoordinates, *, interval_seconds: float = 30.0, progress: ProgressCallback | None = None) -> None:
        """Create the initial progress record before invoking the evaluator.

        Args: run_dir: Owned runtime directory. coordinates: Fixed training axes.
            interval_seconds: Minimum interval for expensive cumulative summaries.
            progress: Optional existing UI callback, independent of persistence.
        Returns: None; existing evaluation directories are never overwritten.
        """
        if interval_seconds < 0:
            raise ValueError("evaluation progress interval must be nonnegative")
        base = run_dir / "evaluation-progress"
        base.mkdir(parents=True, exist_ok=True)
        prefix = f"l{coordinates.lifecycle_step}-o{coordinates.optimizer_step}-e{coordinates.environment_step}"
        sequence = 0
        while True:
            self.directory = base / f"{prefix}-eval{sequence:04d}"
            try:
                self.directory.mkdir()
                break
            except FileExistsError:
                sequence += 1
        self.coordinates = coordinates
        self.interval_seconds = interval_seconds
        self.progress = progress
        self.started = time.monotonic()
        self.last_summary = -float("inf")
        self.last_state = self.started
        self.completed: set[tuple[EvaluationSplit, int, int]] = set()
        self.definitions: dict[EvaluationSplit, tuple[MetricDefinition, ...]] = {}
        self.snapshot: Callable[[], DiagnosticReport] | None = None
        self.summary_count = 0
        self.raw_steps = 0
        self.raw_step_budget: int | None = None
        self.provenance = _production_provenance()
        self._write_state("running")

    def __call__(self, update: ProgressUpdate) -> None:
        """Persist evidence before forwarding one progress event to the UI.

        Args: update: Raw-step advance or zero-step completed-episode event.
        Returns: None; I/O errors propagate instead of silently losing evidence.
        """
        self.raw_steps += update.advance
        if update.total is not None:
            self.raw_step_budget = update.total
        event = update.diagnostics
        if event is not None:
            episode = event.episode
            identity = (episode.split, episode.episode_id, episode.env_id)
            if identity in self.completed:
                raise ValueError("duplicate completed episode progress event")
            if self.definitions.get(episode.split) != event.definitions:
                self.definitions[episode.split] = event.definitions
                _atomic_json(self.directory / "definitions.json", {
                    split: [asdict(item) for item in definitions]
                    for split, definitions in self.definitions.items()
                })
            if event.initial is not None:
                # Save each bounded trace once, before its journal record commits.
                _atomic_json(self.directory / f"trace-{episode.split}-{episode.episode_id}-{episode.env_id}.json", {
                    "initial": _raw_json(asdict(event.initial)),
                    "steps": [_raw_json(asdict(row)) for row in event.trace],
                })
            with (self.directory / "episodes.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(_json_text(asdict(episode)) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.completed.add(identity)
            self.snapshot = event.snapshot
            if time.monotonic() - self.last_summary >= self.interval_seconds:
                self._write_summary(self.snapshot())
            self._write_state("running")
        elif time.monotonic() - self.last_state >= self.interval_seconds:
            self._write_state("running")
        if self.progress is not None:
            self.progress(update)

    def _write_summary(self, report: DiagnosticReport) -> None:
        """Publish a cumulative snapshot using the final-result reduction rules.

        Args: report: Completed episodes only; split and valid counts stay intact.
        Returns: None; exact pooled RMS/P95 are never averaged from wave summaries.
        """
        identities = {(episode.split, episode.episode_id, episode.env_id) for episode in report.episodes}
        if identities != self.completed:
            raise ValueError("partial summary must match durably recorded episodes")
        self.summary_count = len(report.episodes)
        _atomic_json(self.directory / "summary.json", {
            "schema_version": 1, "kind": "partial_evaluation_summary", "partial": True,
            "completed_episodes": self.summary_count, "metrics": dict(report.metrics),
            "protocol": dict(report.protocol),
            "definitions": [asdict(item) for item in report.definitions],
            "capabilities": report.capabilities,
            "missing_capabilities": dict(report.missing_capabilities),
            "coordinates": self.coordinates.as_mapping(),
        })
        self.last_summary = time.monotonic()
        success = report.metrics.get("eval/diagnostics/outcome/success")
        print(f"Evaluation partial: completed={self.summary_count}, diagnostic_SR={success}, output={self.directory}", flush=True)

    def _write_state(self, status: ProgressStatus) -> None:
        """Atomically publish durable counts and freshness, separate from metrics.

        Args: status: Evaluation lifecycle state; abrupt death leaves running.
        Returns: None. Journal lines are authoritative if death precedes this write;
            ignore an incomplete trailing line when inspecting an interrupted file.
        """
        _atomic_json(self.directory / "progress.json", {
            "schema_version": 1, "kind": "evaluation_progress", "status": status,
            "partial": True, "final_metrics_published": False,
            "completed_episodes": len(self.completed),
            "count_scope": "completed_diagnostic_episodes",
            "diagnostic_episode_events_received": self.snapshot is not None,
            "split_episode_counts": {split: sum(key[0] == split for key in self.completed) for split in ("eval", "train", "test")},
            "summary_completed_episodes": self.summary_count,
            "raw_steps": self.raw_steps, "raw_step_budget": self.raw_step_budget,
            "elapsed_seconds": time.monotonic() - self.started,
            "updated_at_unix": time.time(), "pid": os.getpid(),
            "coordinates": self.coordinates.as_mapping(),
            "production_provenance": self.provenance,
            "episode_key_namespace": "unqualified_keys_with_explicit_split",
            "trace_selection": "provisional_per_split_budget; final_report_applies_global_budget",
        })
        self.last_state = time.monotonic()

    def finish(self, status: ProgressStatus, report: DiagnosticReport | None = None) -> None:
        """Flush the latest aggregate and mark the evaluator's terminal state.

        Args: status: completed/interrupted/failed. report: Optional final report.
        Returns: None; completed means evaluator returned, not final publication.
        """
        if report is not None:
            self._write_summary(report)
        elif self.snapshot is not None:
            self._write_summary(self.snapshot())
        self._write_state(status)


def run_evaluation_with_progress(evaluator: EvaluationRunner, policy: EvaluationPolicy, *, run_dir: Path, coordinates: LoggingCoordinates, epoch: int | None = None, progress: ProgressCallback | None = None) -> EvalResult:
    """Execute an unchanged evaluation with durable partial diagnostics.

    Args: evaluator/policy: Existing public evaluation contracts. run_dir: Runtime
        artifact root. coordinates: Fixed caller axes. epoch: Artifact coordinate.
        progress: Optional UI callback; persistence works with tqdm disabled.
    Returns: Original complete result. Interrupts/errors propagate after saving
        completed evidence; they cannot return a partial result for model selection.
    """
    writer = EvaluationProgressWriter(run_dir, coordinates, progress=progress)
    try:
        result = evaluator.run(policy, epoch=epoch, progress=writer)
    except BaseException as error:
        try:
            writer.finish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        except Exception as persistence_error:
            error.add_note(f"Partial evaluation flush also failed: {persistence_error}")
        raise
    writer.finish("completed", result.diagnostics)
    return result
