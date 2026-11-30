"""Small execution hook joining task-owned primitive sampling and public results."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

from dp_modified.core.types import EvalResult, ProgressUpdate
from dp_modified.diagnostics.rollout import RolloutDiagnostics
from dp_modified.diagnostics.types import ActionArray, ActionSemantics, DiagnosticEpisodeProgress, DiagnosticOptions, DiagnosticThresholds, EvaluationSplit, InitialStateRecord, PrimitiveStepRecord
from dp_modified.envs.diagnostic_adapters import DiagnosticAdapter, PrimitiveSampler


class EvaluationDiagnosticSession:
    """Evaluation-only episode state; never enters policy state or training replay."""

    def __init__(self, options: DiagnosticOptions = DiagnosticOptions(), thresholds: DiagnosticThresholds = DiagnosticThresholds(), *, progress: Callable[[ProgressUpdate], None] | None = None) -> None:
        """Create inactive state from options/thresholds and optional event callback.

        Args: options/thresholds: Diagnostic scope and physical thresholds.
            progress: Synchronous callback for completed episodes, zero raw steps.
        Returns: None; construction does not call the simulator or policy.
        """
        self.options = options
        self.progress = progress
        self.thresholds = thresholds
        self.rollout: RolloutDiagnostics | None = None
        self.samplers: dict[tuple[EvaluationSplit, int, int], PrimitiveSampler] = {}

    def begin(self, adapter: DiagnosticAdapter, episode_id: int, env_id: int = 0, *, split: EvaluationSplit = "eval") -> None:
        """Sample initial state via adapter for episode_id/env_id; return None."""
        if self.options.preset == "off":
            return
        sampler = PrimitiveSampler(adapter, episode_id, env_id)
        adapter.configure_thresholds(self.thresholds)
        self.begin_records(adapter, replace(sampler.initial(), split=split))
        self.samplers[(split, episode_id, env_id)] = sampler

    def begin_records(self, adapter: DiagnosticAdapter, initial: InitialStateRecord) -> None:
        """Start worker-provided initial with adapter capabilities; return None."""
        self.begin_worker(initial, adapter.semantics, adapter.capabilities, adapter.dt_s, adapter.protocol)

    def begin_worker(self, initial: InitialStateRecord, semantics: ActionSemantics, capabilities: tuple[str, ...], dt_s: float, protocol: Mapping[str, str | float | int] | None = None) -> None:
        """Start worker initial with owned semantics/capabilities/dt_s; return None."""
        if self.options.preset == "off":
            return
        if self.rollout is None:
            self.rollout = RolloutDiagnostics(semantics, self.options, capabilities=capabilities, thresholds=self.thresholds, protocol={"dt_s": dt_s, "filter": "none", "sampling": "control_rate", "derivative_time_rtol": 1e-9, "derivative_time_atol": 1e-9, "path_net_min_displacement": 1e-6, **dict(protocol or {})})
        self.rollout.reset(initial)

    def observe(self, episode_id: int, env_id: int, requested_action: ActionArray, *, chunk_id: int, chunk_index: int, reward: float, success: bool | None, terminated: bool, truncated: bool, info: Mapping[str, object], split: EvaluationSplit = "eval") -> None:
        """Observe executed action (Da,) and production outcome; return None."""
        if self.options.preset == "off":
            return
        sampler = self.samplers[(split, episode_id, env_id)]
        self.observe_record(replace(sampler.after_step(requested_action, chunk_id=chunk_id, chunk_index=chunk_index, reward=reward, success=success, terminated=terminated, truncated=truncated, info=info), split=split))

    def observe_record(self, record: PrimitiveStepRecord) -> None:
        """Observe pre-reset typed record from current execution/worker; return None."""
        if self.rollout is not None:
            self.rollout.observe(record)

    def end(self, episode_id: int, env_id: int = 0, *, split: EvaluationSplit = "eval") -> None:
        """Finalize and emit durable-output evidence without changing stop semantics.

        Args: episode_id/env_id/split: Active episode identity.
        Returns: None; the callback receives one completed episode, never a live
            truncated fragment. Aggregate computation remains lazy.
        """
        if self.rollout is not None:
            episode = self.rollout.finalize_episode(episode_id, env_id, split=split)
            if self.progress is not None:
                selected = episode.trace_selected
                payload = DiagnosticEpisodeProgress(
                    episode, self.rollout.split_catalogues[split].definitions(),
                    self.rollout.traces[-1] if selected else (),
                    self.rollout.trace_initials[-1] if selected else None,
                    self.rollout.summarize,
                )
                self.progress(ProgressUpdate(0, phase="episode_completed", fields={"completed_episodes": len(self.rollout.episodes)}, diagnostics=payload))
        self.samplers.pop((split, episode_id, env_id), None)

    def attach(self, result: EvalResult) -> EvalResult:
        """Merge finite diagnostics into result; return same public result object."""
        if self.rollout is not None:
            result.diagnostics = self.rollout.summarize()
            result.metrics.update(result.diagnostics.metrics)
        return result
