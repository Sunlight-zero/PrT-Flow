"""Thin shared RL training host, cadence, checkpoint, and resume services."""

from __future__ import annotations

from dp_modified.training.diagnostic_publication import publish_evaluation
from dp_modified.training.evaluation_progress import run_evaluation_with_progress

import copy
import json
import re
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch

from dp_modified.core.policy_artifacts import finalize_policy_artifact
from dp_modified.core.types import EvalResult
from dp_modified.eval.base import EvaluationRunner
from dp_modified.rl.contracts.algorithm import RLAlgorithm
from dp_modified.rl.contracts.collection import CollectedBatch, CollectionFacts, Collector, ConsumedRows, DiscardedEpisode
from dp_modified.rl.collection.episode_statistics import ReceiptLedger
from dp_modified.eval.base import validate_eval_result
from dp_modified.rl.contracts.training import RLDataPipelineCheckpoint
from dp_modified.rl.contracts.types import RLProgress, RLUpdateResult, validate_transition_contract
from dp_modified.rl.runtime.checkpoint import RL_SCHEMA_VERSION, require_rl_payload
from dp_modified.rl.runtime.options import ModelCheckpointCoordinate, parse_rl_options
from dp_modified.rl.runtime.replay_artifacts import ReplayArtifactStore
from dp_modified.rl.runtime.updates import PendingUpdateLedger
from dp_modified.rl.runtime.metrics import CommittedMetricPublisher, write_metric_schema
from dp_modified.rl.runtime.provenance import verify_environment_semantics_hash
from dp_modified.envs.semantics import EnvironmentSemanticDescriptor, EnvironmentSemanticProvider
from dp_modified.training.checkpoint import TopKCheckpointManager, load_checkpoint, save_checkpoint
from dp_modified.core.checkpoint_types import (
    RLCountOriginPayload,
    RLDataPipelinePayload,
    RLFullCheckpoint,
    RLModelCheckpoint,
)
from dp_modified.training.loggers import LocalMetricLogger, WandbLogger, write_wandb_run_identity
from dp_modified.training.logging_types import LoggingCoordinates
from dp_modified.rl.runtime.rng import (
    _rng_state_dict,
    _preserve_global_rng_for_evaluation,
    _parse_global_rng_state_for_runtime,
    _commit_global_rng_state,
)
from dp_modified.rl.runtime.progress import next_due, resume_due, parse_progress


class RLTrainer:
    """Provide the minimal ``RLTrainingHost`` consumed by real algorithms."""

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        collector: Collector,
        algorithm: RLAlgorithm,
        evaluator: EvaluationRunner,
        run_dir: Path,
        environment_semantics: EnvironmentSemanticDescriptor | None = None,
    ) -> None:
        """Initialize typed host state and optionally restore a full checkpoint.

        Args:
            config: Resolved raw run configuration for the common options parser.
            collector: Method-owned collector of canonical float32 B-row transitions.
            algorithm: Method-owned updates and policy/checkpoint state.
            evaluator: Task-owned rollout and finite scalar metric provider.
            run_dir: Artifact/log destination, excluded from semantic identity.
            environment_semantics: Explicit parsed owner descriptor; when None,
                obtained from collector.factory's semantic provider capability.
        Returns:
            None after initialization; absent owner semantics fail before resume.
        """

        self._closed = False
        self._final_checkpoint_succeeded = False
        self._replay_artifacts = ReplayArtifactStore(Path(run_dir).resolve())
        self.config = dict(config)
        self.collector = collector
        self.algorithm = algorithm
        self.evaluator = evaluator
        self._wandb: WandbLogger | None = None
        try:
            if environment_semantics is None:
                factory = getattr(collector, "factory", None)
                if not isinstance(factory, EnvironmentSemanticProvider):
                    raise ValueError("RL host requires an environment-owned semantic descriptor.")
                environment_semantics = factory.semantic_descriptor
            self.environment_semantics = environment_semantics
            self._count_origin = RLCountOriginPayload(kind="native", legacy_coordinates=None, source_checkpoint_sha256=None)
            self.run_dir = Path(run_dir).resolve()
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.options = parse_rl_options(config, run_dir=self.run_dir)
            self._progress = RLProgress(0, 0, 0, 0, "init", 0)
            self._last_evaluated_progress: int | None = None
            self._last_evaluation_result: EvalResult | None = None
            self._initial_model_saved = False
            self._saved_model_coordinates: set[ModelCheckpointCoordinate] = set()
            self._next_eval = next_due(
                0,
                self.options.evaluation.every_steps,
                self.options.evaluation.start_step,
            )
            self._next_checkpoint = next_due(0, self.options.checkpoint.every_steps)
            self._updates = PendingUpdateLedger()
            self._receipt_ledger = ReceiptLedger()
            self._metrics = CommittedMetricPublisher(
                every_steps=self.options.logging_every_steps,
                step_every_updates=self.options.logging_step_every_updates,
            )
            write_metric_schema(self.run_dir)
            self._fit_started_monotonic: float | None = None
            self.topk_manager = TopKCheckpointManager(
                directory=self.run_dir / "checkpoints",
                k=self.options.checkpoint.topk.k,
                mode=self.options.checkpoint.topk.mode,
                monitor_key=self.options.evaluation.monitor_key,
            )
            resume_from = config.get("resume_from")
            self.logger = LocalMetricLogger(self.run_dir)
            logging_mapping = config.get("logging", {})
            logging_enabled = bool(logging_mapping.get("wandb", False)) if isinstance(logging_mapping, Mapping) else False
            self._wandb = WandbLogger(
                logging_enabled,
                self._wandb_init_kwargs(logging_mapping, config),
                x_axis=self.options.logging_axis,
            )
            if logging_enabled:
                mode = (
                    str(logging_mapping.get("wandb_mode", "online"))
                    if isinstance(logging_mapping, Mapping)
                    else "online"
                )
                write_wandb_run_identity(
                    self.run_dir,
                    self.wandb,
                    mode=mode,
                    name=str(config.get("name", self.run_dir.name)),
                )
            if resume_from is not None:
                self._load_resume(Path(str(resume_from)))
            (self.run_dir / "count-origin.json").write_text(json.dumps(self._count_origin, indent=2) + "\n", encoding="utf-8")
        except BaseException:
            self.close()
            raise

    @property
    def progress(self) -> RLProgress:
        """Return the latest fully committed progress."""

        return self._progress

    @property
    def wandb(self) -> WandbLogger:
        """Return the initialized W&B logger after constructor preflight.

        Returns:
            The disabled or enabled logger owned by this trainer.

        Raises:
            RuntimeError: If initialization failed before logger construction.
        """

        if self._wandb is None:
            raise RuntimeError("RL W&B logger is unavailable before initialization completes.")
        return self._wandb


    def _wandb_init_kwargs(
        self,
        logging_mapping: object,
        config: Mapping[str, object],
    ) -> dict[str, Any]:
        """Build explicit W&B identity and mode from the resolved config."""

        kwargs: dict[str, Any] = {
            "config": dict(config),
            "name": str(config.get("name", self.run_dir.name)),
        }
        if not isinstance(logging_mapping, Mapping) or not bool(logging_mapping.get("wandb", False)):
            return kwargs
        mode = str(logging_mapping.get("wandb_mode", "online"))
        if mode not in {"online", "offline"}:
            raise ValueError("logging.wandb_mode must be 'online' or 'offline'.")
        kwargs["mode"] = mode
        for config_key, wandb_key in (
            ("wandb_project", "project"),
            ("wandb_entity", "entity"),
            ("wandb_group", "group"),
            ("wandb_id", "id"),
            ("wandb_resume", "resume"),
        ):
            value = logging_mapping.get(config_key)
            if value is not None and str(value):
                kwargs[wandb_key] = str(value)
        tags = logging_mapping.get("wandb_tags")
        if tags is not None:
            if not isinstance(tags, list) or not all(isinstance(tag, str) and tag for tag in tags):
                raise ValueError("logging.wandb_tags must be a list of non-empty strings.")
            kwargs["tags"] = list(tags)
        return kwargs

    def collect(self) -> Iterator[CollectedBatch]:
        """Yield validated canonical collector batches to the algorithm."""

        for collected in self.collector:
            if not isinstance(collected, CollectedBatch):
                raise TypeError("collector must yield CollectedBatch instances.")
            validate_transition_contract(collected.transitions)
            if collected.facts is not None:
                receipt = self._receipt_ledger.issue(collected.facts, int(collected.transitions.batch_size[0]))
                collected = replace(collected, receipt=receipt)
            yield collected

    def record_update(
        self,
        result: RLUpdateResult,
        *,
        run_step: int,
        stage: str,
        stage_step: int,
    ) -> None:
        """Cache metrics from one completed optimizer update.

        The metrics are written only by the following safe commit, so a
        partially completed offline pair cannot produce a successful cadence
        checkpoint.

        Args:
            result: Numeric scalar measurements and typed committed update counts.
            run_step: Future absolute lifecycle coordinate shared by this commit.
            stage: Non-empty algorithm stage label.
            stage_step: Positive coordinate within that stage.
        Returns:
            None; publication waits for commit_safe_step.
        """

        self._updates.record(result, committed_run_step=self._progress.run_steps,
                             run_step=run_step, stage=stage, stage_step=stage_step)

    def synchronize_collection_policy(self) -> None:
        """Synchronize current actor weights into the collector backend."""

        self.collector.update_policy_weights()

    def write_step_artifact(
        self,
        *,
        name: str,
        payload: Mapping[str, object],
    ) -> Path:
        """Atomically persist an immutable method artifact under the run root.

        Args:
            name: Unique lowercase filename below ``research-artifacts``.
            payload: Tensor/scalar mapping that can be loaded on CPU.

        Returns:
            Path to the completed artifact.

        Raises:
            ValueError: If the filename is unsafe or already exists.
        """

        if re.fullmatch(r"[a-z0-9][a-z0-9_.-]*\.pt", name) is None:
            raise ValueError("step artifact name must be a safe lowercase .pt filename.")
        directory = self.run_dir / "research-artifacts"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        if path.exists():
            raise ValueError(f"step artifact already exists: {path}")
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.stem}_",
                suffix=".pt",
                dir=directory,
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
            torch.save(dict(payload), temporary_path)
            temporary_path.replace(path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return path

    def commit_safe_step(
        self,
        *,
        run_step: int,
        stage: str,
        stage_step: int,
        env_steps: int = 0,
        collected_batches: int = 0,
        force_evaluation: bool = False,
        consumed: Sequence[ConsumedRows] = (),
    ) -> RLProgress:
        """Commit one complete logical step and run due host services.

        Args:
            run_step: Strictly increasing absolute lifecycle coordinate.
            stage: Algorithm-owned non-empty stage label.
            stage_step: Positive committed coordinate within that stage.
            env_steps: Non-negative primitive environment-step increment.
            collected_batches: Non-negative committed collection-batch increment.
            force_evaluation: Evaluate this coordinate even outside the cadence.
            consumed: Exact collection rows committed with these updates.

        Returns:
            Committed progress after metric publication, due evaluation and
            checkpoints. Configured model artifacts match exact stage/step
            coordinates and do not themselves add evaluation events.
        """

        if run_step <= self._progress.run_steps:
            raise ValueError(f"RL run_step must increase strictly: {run_step} <= {self._progress.run_steps}.")
        if not stage or stage_step <= 0:
            raise ValueError("safe commit requires a non-empty stage and positive stage_step.")
        if env_steps < 0 or collected_batches < 0:
            raise ValueError("safe commit increments must be non-negative.")
        self._updates.validate_commit(run_step, stage, stage_step)
        self._receipt_ledger.validate(consumed)
        optimizer_steps = self._updates.optimizer_steps
        if consumed:
            self._receipt_ledger.commit(consumed)
            self._metrics.record_collection(self._receipt_ledger.committed_outcomes,
                                            self._receipt_ledger.committed_discarded)
        self._progress = RLProgress(
            int(run_step),
            self._progress.env_steps + int(env_steps),
            self._progress.update_steps + optimizer_steps,
            self._progress.collected_batches + int(collected_batches),
            str(stage),
            int(stage_step),
            self._progress.learner_updates + self._updates.learner_steps,
            self._progress.decision_transitions + (self._receipt_ledger.committed_decisions if consumed else 0),
            self._progress.collection_rounds + (self._receipt_ledger.completed_batches if consumed else 0),
        )
        self._metrics.publish(self._updates.records, progress=self._progress,
                              elapsed_seconds=self._fit_elapsed_seconds(),
                              logger=self.logger, wandb=self.wandb)
        for update in self._updates.records:
            report = update.diagnostics
            if report is None:
                continue
            coordinates = LoggingCoordinates(run_step, self._progress.update_steps, self._progress.env_steps)
            publish_evaluation(EvalResult(dict(report.metrics), diagnostics=report), self.logger, self.wandb, coordinates=coordinates, options=self.options.diagnostic_publication, context={"kind": "committed_training_diagnostics", "train/stage": stage})
        self._updates.clear()

        due_eval = self._next_eval is not None and run_step >= self._next_eval
        if force_evaluation or due_eval:
            self._evaluate_and_log()
            self._next_eval = next_due(
                run_step,
                self.options.evaluation.every_steps,
                self.options.evaluation.start_step,
            )
        if self._next_checkpoint is not None and run_step >= self._next_checkpoint:
            checkpoint_name = f"step_{run_step:08d}.pt"
            self.save_checkpoint(name=checkpoint_name)
            self._next_checkpoint = next_due(run_step, self.options.checkpoint.every_steps)
        self._save_scheduled_model_checkpoint()
        return self._progress


    def fit(self) -> None:
        """Run optional initial evaluation, the workflow, and finalization.

        Args:
            None; lifecycle evaluation switches come from shared run options.

        Returns:
            ``None`` after configured final evaluation, any model artifact configured for
            the exact final stage/step, and the full-state ``last.pt``. This
            finalization also applies when no online collection was requested
            or a resumed run already reached its configured endpoint.
        """

        self._fit_started_monotonic = time.monotonic()
        try:
            if self.options.evaluation.evaluate_at_start and self._progress.run_steps == 0:
                self._evaluate_and_log()
            self.algorithm.run(self)
            if self._updates.records:
                raise RuntimeError("algorithm returned with an uncommitted optimizer update.")
            if self._receipt_ledger.pending_batches:
                raise RuntimeError("algorithm returned with uncommitted collection rows.")
            if self.options.evaluation.evaluate_at_end and self._last_evaluated_progress != self._progress.run_steps:
                self._evaluate_and_log()
            self._save_scheduled_model_checkpoint()
            self.save_checkpoint()
            self._final_checkpoint_succeeded = True
        finally:
            self.close()

    def close(self) -> None:
        """Close runtime resources, then reclaim a safely snapshotted live clone."""

        if self._closed:
            return
        self._closed = True
        cleanup_error: BaseException | None = None
        try:
            self.collector.shutdown()
        except BaseException as error:
            cleanup_error = error
        pipeline_closed = False
        try:
            close_pipeline = getattr(self.algorithm, "close_data_pipeline", None)
            if callable(close_pipeline):
                close_pipeline()
            pipeline_closed = True
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
        if self._wandb is not None:
            try:
                self._wandb.finish()
            except BaseException as error:
                if cleanup_error is None:
                    cleanup_error = error
        if pipeline_closed and self._replay_artifacts.live_lock is not None:
            reap_without_final = getattr(self.algorithm, "reap_resume_clone_on_close_without_final_checkpoint", None)
            should_delete = self._replay_artifacts.live_directory is not None and (
                self._final_checkpoint_succeeded
                or (
                    self._fit_started_monotonic is None
                    and (not callable(reap_without_final) or bool(reap_without_final()))
                )
            )
            try:
                self._replay_artifacts.close_live(delete=should_delete)
            except BaseException as error:
                if cleanup_error is None:
                    cleanup_error = error
        if cleanup_error is not None:
            # A transient close failure must remain retryable. In particular,
            # the live replay lock stays held until its memmaps are confirmed
            # closed, so retrying cannot race a later resume's stale reaper.
            self._closed = False
            raise cleanup_error

    def _fit_elapsed_seconds(self) -> float:
        """Return monotonic training time since :meth:`fit` began."""

        if self._fit_started_monotonic is None:
            return 0.0
        return time.monotonic() - self._fit_started_monotonic

    def save_checkpoint(self, *, name: str = "last.pt") -> Path:
        """Save a schema-2 full-state checkpoint after a safe boundary.

        Args:
            name: Filename below ``<run_dir>/checkpoints``.

        Returns:
            Path of the complete runtime checkpoint.

        Raises:
            RuntimeError: If an optimizer update has not reached its safe
                commit boundary.
            ValueError: If replay persistence is requested but the algorithm
                exposes no data-pipeline checkpoint.
        """

        if self._updates.records:
            raise RuntimeError("cannot checkpoint while an optimizer update is pending safe commit.")
        checkpoint_dir = self.run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        pipeline_payload: RLDataPipelinePayload | None = None
        path = checkpoint_dir / name
        new_snapshot_directories: set[Path] = set()
        temporary_path: Path | None = None
        try:
            if self.options.checkpoint.save_replay:
                checkpoint = self.algorithm.data_pipeline_checkpoint()
                if checkpoint is None:
                    raise ValueError("checkpoint.save_replay=true but algorithm has no data-pipeline checkpoint.")
                immutable = self._replay_artifacts.snapshot(checkpoint, checkpoint_name=name, run_step=self._progress.run_steps)
                new_snapshot_directories = {
                    artifact.path.parent.resolve() for artifact in immutable.artifacts.values()
                }
                pipeline_payload = self._replay_artifacts.serialize(immutable)
            payload = RLFullCheckpoint(
                schema_version=RL_SCHEMA_VERSION,
                workflow="rl",
                algorithm=self.options.algorithm_type,
                checkpoint_kind="full_state",
                policy_state=dict(self.algorithm.policy_state_dict()),
                environment_semantics=self.environment_semantics.mapping(),
                environment_semantics_sha256=self.environment_semantics.sha256(),
                count_origin=copy.deepcopy(self._count_origin),
                collection_boundary_state={"pending_rows": self._receipt_ledger.pending_rows,
                    "statistics_resume_semantics": "new_generation_drop_unfinished_accounting"},
                algorithm_state=dict(self.algorithm.algorithm_state_dict()),
                runtime_state={
                    "progress": {
                        "run_steps": self._progress.run_steps,
                        "env_steps": self._progress.env_steps,
                        "update_steps": self._progress.update_steps,
                        "collected_batches": self._progress.collected_batches,
                        "stage": self._progress.stage,
                        "stage_steps": self._progress.stage_steps,
                        "learner_updates": self._progress.learner_updates,
                        "decision_transitions": self._progress.decision_transitions,
                        "collection_rounds": self._progress.collection_rounds,
                    },
                    "last_evaluated_progress": self._last_evaluated_progress,
                    "next_evaluation_run_steps": self._next_eval,
                    "next_checkpoint_run_steps": self._next_checkpoint,
                    "next_logging_run_steps": self._metrics.next_log,
                },
                collector_state=dict(self.collector.state_dict()),
                data_pipeline_state=pipeline_payload,
                rng_states=_rng_state_dict(),
                resolved_config=copy.deepcopy(self.config),
                topk_state=self.topk_manager.state_dict(),
                resume_semantics="new_episode_boundary",
            )
            template = self.algorithm.policy_artifact_template
            if template is not None:
                descriptor = finalize_policy_artifact(template, self.config, payload)
                payload["policy_artifact"] = descriptor.to_mapping()
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.stem}_",
                suffix=".pt",
                dir=checkpoint_dir,
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
            save_checkpoint(payload, temporary_path, formats=["pt"])
            temporary_path.replace(path)
            temporary_path = None
        except BaseException:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            for directory in new_snapshot_directories:
                self._replay_artifacts.remove_snapshot(directory)
            raise
        self._prune_periodic_checkpoints()
        self._replay_artifacts.cleanup_unreferenced_snapshots()
        return path

    def _prune_periodic_checkpoints(self) -> None:
        """Apply the configured full-state periodic checkpoint retention."""

        keep = self.options.checkpoint.periodic_keep
        if keep is None:
            return
        pattern = re.compile(r"step_(\d{8})\.pt")
        periodic: list[tuple[int, Path]] = []
        for path in (self.run_dir / "checkpoints").glob("step_*.pt"):
            match = pattern.fullmatch(path.name)
            if match is not None:
                periodic.append((int(match.group(1)), path))
        periodic.sort(key=lambda item: item[0])
        for _, path in periodic[:-keep]:
            path.unlink()


    def _evaluate_and_log(self) -> None:
        """Run one evaluation at the current committed run coordinate."""

        if self._last_evaluated_progress == self._progress.run_steps:
            return
        suspend = getattr(self.collector, "suspend_for_evaluation", None)
        resume = getattr(self.collector, "resume_after_evaluation", None)
        evaluation_started = time.monotonic()
        with _preserve_global_rng_for_evaluation():
            if callable(suspend):
                boundary = suspend()
                if boundary is not None:
                    if not isinstance(boundary, tuple) or any(not isinstance(item, DiscardedEpisode) for item in boundary):
                        raise TypeError("evaluation suspension must return discarded episode facts or None.")
                    if boundary:
                        facts = CollectionFacts(torch.empty(0, dtype=torch.int64), "primitive", "environment", discarded=boundary)
                        receipt = self._receipt_ledger.issue(facts, 0)
                        boundary_metrics = self._receipt_ledger.commit((ConsumedRows(receipt, 0, 0),))
                        coordinates = LoggingCoordinates(lifecycle_step=self._progress.run_steps,
                            optimizer_step=self._progress.update_steps, environment_step=self._progress.env_steps)
                        context = {"train/stage": self._progress.stage, "collection_boundary": "evaluation"}
                        self.logger.log_metrics(boundary_metrics, coordinates=coordinates, context=context)
                        self.wandb.log_metrics(boundary_metrics, coordinates=coordinates, context=context)
            try:
                result = run_evaluation_with_progress(
                    self.evaluator, self.algorithm.evaluation_policy,
                    run_dir=self.logger.run_dir,
                    coordinates=LoggingCoordinates(self._progress.run_steps, self._progress.update_steps, self._progress.env_steps),
                    epoch=self._progress.run_steps,
                )
            finally:
                if callable(resume):
                    resume()
        evaluation_seconds = time.monotonic() - evaluation_started
        validate_eval_result(result)
        metrics = dict(result.metrics)
        metrics.update(
            {
                "train/run_steps": self._progress.run_steps,
                "train/env_steps": self._progress.env_steps,
                "train/update_steps": self._progress.update_steps,
                "train/collected_batches": self._progress.collected_batches,
                "train/stage_steps": self._progress.stage_steps,
                "train/learner_updates": self._progress.learner_updates,
                "train/decision_transitions": self._progress.decision_transitions,
                "train/collection_rounds": self._progress.collection_rounds,
                "eval/wall_seconds": evaluation_seconds,
                "eval/video_count": len(result.artifacts),
                "system/fit_elapsed_seconds": self._fit_elapsed_seconds(),
            }
        )
        initial_coordinate = self._is_initial_model_coordinate()
        coordinates = LoggingCoordinates(
            lifecycle_step=self._progress.run_steps,
            optimizer_step=self._progress.update_steps,
            environment_step=self._progress.env_steps,
        )
        result.metrics.update(metrics)
        publish_evaluation(result, self.logger, self.wandb, coordinates=coordinates, options=self.options.diagnostic_publication, video_fps=self.options.evaluation.fps)
        artifact_records = self.wandb.last_artifact_records
        if artifact_records:
            with (self.run_dir / "wandb-artifacts.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(artifact_records, ensure_ascii=False, sort_keys=True) + "\n")
        self._last_evaluated_progress = self._progress.run_steps
        self._last_evaluation_result = result
        score = result.metrics.get(self.options.evaluation.monitor_key)
        if isinstance(score, (float, int)):
            numeric_score = float(score)
            initial_name = self.options.checkpoint.initial_model_name
            if initial_name is not None and initial_coordinate:
                self._save_model_checkpoint(initial_name, numeric_score)
                self._initial_model_saved = True
            self._save_topk(numeric_score, self._progress.run_steps)
        else:
            raise ValueError(
                "evaluation.monitor_key requires "
                f"{self.options.evaluation.monitor_key!r} to be a numeric metric."
            )

    def _is_initial_model_coordinate(self) -> bool:
        """Return the first ordinary evaluation coordinate for model saving.

        The named initial model is an artifact convenience, not a training
        gate: it is saved at the first evaluation before any environment
        collection or optimizer update has been committed.
        """

        return (
            not self._initial_model_saved
            and self._progress.env_steps == 0
            and self._progress.update_steps == 0
            and self._progress.collected_batches == 0
        )

    def _save_scheduled_model_checkpoint(self) -> None:
        """Retain the exact configured stage endpoint as an actor-only artifact.

        Returns:
            ``None`` after saving a matching coordinate once per invocation,
            or without writing when no coordinate matches. Filenames are
            outside periodic/top-k retention; the artifact records stage-step
            selection rather than inventing a task-evaluation score. No replay,
            learner, or optimizer state is included.
        """

        coordinate = ModelCheckpointCoordinate(self._progress.stage, self._progress.stage_steps)
        if coordinate not in self.options.checkpoint.model_at or coordinate in self._saved_model_coordinates:
            return
        self._save_model_checkpoint(
            f"model_{coordinate.stage}_{coordinate.step:08d}.pt",
            float(coordinate.step),
            monitor_key="train/stage_steps",
        )
        self._saved_model_coordinates.add(coordinate)

    def _save_model_checkpoint(self, name: str, score: float, *, monitor_key: str | None = None) -> None:
        """Save one named actor-only checkpoint outside top-k retention.

        Args:
            name: Validated filename below ``<run_dir>/checkpoints``.
            score: Numeric selection value: evaluation score for top-k/initial
                snapshots, or exact stage coordinate for scheduled snapshots.
            monitor_key: Explicit selection metric, defaulting to the configured
                evaluation monitor for existing top-k/initial artifacts.

        Returns:
            ``None`` after the actor-only checkpoint has been written.
        """

        payload = RLModelCheckpoint(
            schema_version=RL_SCHEMA_VERSION,
            workflow="rl",
            algorithm=self.options.algorithm_type,
            checkpoint_kind="model",
            policy_state=dict(self.algorithm.policy_state_dict()),
            environment_semantics=self.environment_semantics.mapping(),
            environment_semantics_sha256=self.environment_semantics.sha256(),
            count_origin=copy.deepcopy(self._count_origin),
            resolved_config=copy.deepcopy(self.config),
            monitor_key=self.options.evaluation.monitor_key if monitor_key is None else monitor_key,
            monitor_value=score,
            run_steps=self._progress.run_steps,
            env_steps=self._progress.env_steps,
            update_steps=self._progress.update_steps,
        )
        template = self.algorithm.policy_artifact_template
        if template is not None:
            descriptor = finalize_policy_artifact(template, self.config, payload)
            payload["policy_artifact"] = descriptor.to_mapping()
        save_checkpoint(
            payload,
            self.run_dir / "checkpoints" / name,
            formats=["pt"],
        )

    def _save_topk(self, score: float, progress: int) -> None:
        """Save actor-only model state through the shared top-k manager."""

        def save_model(name: str) -> None:
            self._save_model_checkpoint(name, score)

        self.topk_manager.register(score, progress, save_model)

    def _load_resume(self, checkpoint_path: Path) -> None:
        """Restore current typed state, then create the preserved new episode boundary."""

        loaded = require_rl_payload(load_checkpoint(checkpoint_path), checkpoint_kind="full_state")
        payload = cast(RLFullCheckpoint, loaded)
        if payload.get("algorithm") != self.options.algorithm_type:
            raise ValueError("resume checkpoint algorithm does not match resolved config.")
        checkpoint_config = payload.get("resolved_config")
        if not isinstance(checkpoint_config, Mapping):
            raise ValueError("RL full-state resume requires checkpoint resolved_config mapping.")
        verify_environment_semantics_hash(
            payload["environment_semantics_sha256"], payload["environment_semantics"], self.environment_semantics,
        )
        self._count_origin = copy.deepcopy(payload["count_origin"])
        (self.run_dir / "count-origin.json").write_text(json.dumps(self._count_origin, indent=2) + "\n", encoding="utf-8")
        (self.run_dir / "resume-accounting.json").write_text(json.dumps({
            "source_boundary": payload["collection_boundary_state"],
            "action": "drop pending receipts and unfinished observations; start fresh collector generation",
            "committed_progress_unchanged": True,
        }, indent=2) + "\n", encoding="utf-8")
        staged_global_rng = _parse_global_rng_state_for_runtime(payload.get("rng_states"))
        runtime_state = payload.get("runtime_state")
        algorithm_state = payload.get("algorithm_state")
        collector_state = payload.get("collector_state")
        if not isinstance(runtime_state, Mapping) or not isinstance(algorithm_state, Mapping) or not isinstance(collector_state, Mapping):
            raise ValueError("RL full-state checkpoint is missing runtime, algorithm, or collector state.")
        progress = runtime_state.get("progress")
        if not isinstance(progress, Mapping):
            raise ValueError("RL full-state checkpoint is missing runtime_state.progress.")
        self._progress = parse_progress(progress)
        last_evaluated = runtime_state.get("last_evaluated_progress")
        if last_evaluated is not None and (
            not isinstance(last_evaluated, int) or isinstance(last_evaluated, bool)
        ):
            raise ValueError("runtime_state.last_evaluated_progress must be an integer or null.")
        self._last_evaluated_progress = last_evaluated
        self._initial_model_saved = last_evaluated is not None
        self.algorithm.load_algorithm_state_dict(algorithm_state)
        checkpoint_root = checkpoint_path.resolve().parent.parent
        self._load_pipeline(payload.get("data_pipeline_state"), source_root=checkpoint_root)
        policy_state = payload.get("policy_state")
        if not isinstance(policy_state, Mapping):
            raise ValueError("RL full-state checkpoint is missing policy_state.")
        self.algorithm.load_policy_state_dict(policy_state)
        self.collector.load_state_dict(collector_state)
        validate_resume_progress = getattr(self.algorithm, "validate_resume_progress", None)
        if callable(validate_resume_progress):
            validate_resume_progress(self._progress, collector_state)
        trajectory_value = collector_state.get("trajectory_id", 0)
        if not isinstance(trajectory_value, int) or isinstance(trajectory_value, bool):
            raise ValueError("collector_state.trajectory_id must be an integer.")
        trajectory_id = trajectory_value + 1
        self.collector.on_resume_boundary(trajectory_id=trajectory_id)
        self.topk_manager.load_state_dict(payload.get("topk_state"))
        self._next_eval = resume_due(
            runtime_state.get("next_evaluation_run_steps"),
            self._progress.run_steps,
            self.options.evaluation.every_steps,
            self.options.evaluation.start_step,
        )
        self._next_checkpoint = resume_due(
            runtime_state.get("next_checkpoint_run_steps"),
            self._progress.run_steps,
            self.options.checkpoint.every_steps,
        )
        self._metrics.next_log = resume_due(
            runtime_state.get("next_logging_run_steps"),
            self._progress.run_steps,
            self.options.logging_every_steps,
        )
        _commit_global_rng_state(staged_global_rng)

    def _load_pipeline(self, value: object, *, source_root: Path) -> None:
        """Resolve embedded pipeline state and its run-relative artifacts.

        Args:
            value: Serialized embedded pipeline mapping or ``None`` when replay
                persistence is disabled.
            source_root: Run root against which checkpoint-relative artifacts
                are resolved.

        Returns:
            ``None`` after the algorithm has received its resolved pipeline
            checkpoint.

        Raises:
            ValueError: If the embedded schema is malformed or required state
                is absent.
        """

        checkpoint = self._replay_artifacts.resolve(value, source_root=source_root, required=self.options.checkpoint.save_replay)
        self._load_resolved_pipeline(checkpoint)


    def _load_resolved_pipeline(
        self,
        checkpoint: RLDataPipelineCheckpoint | None,
    ) -> None:
        """Copy and load one already validated pipeline checkpoint.

        Args:
            checkpoint: Resolved source state and artifacts, or ``None`` when
                replay persistence is intentionally disabled.

        Returns:
            ``None`` after the algorithm owns the loaded pipeline state.
        """

        with self._replay_artifacts.prepare_resume(checkpoint) as writable:
            self.algorithm.load_data_pipeline_checkpoint(writable)


__all__ = ["RLTrainer"]
