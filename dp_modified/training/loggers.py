"""Centralized experiment logging."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

import torch

from dp_modified.core.types import MetadataScalar, MetricValue
from dp_modified.training.logging_types import LoggingAxis, LoggingCoordinates, parse_logging_axis
from dp_modified.diagnostics.options import PublicationOptions
from dp_modified.diagnostics.types import DiagnosticArtifact, DiagnosticReport


LogRecordValue = float | int | str | bool | None


def load_wandb_run_id(run_dir: str | Path) -> str | None:
    """Load the stable W&B run id recorded by an earlier training process.

    Args:
        run_dir: Training output directory containing ``wandb_run.json`` or a
            legacy W&B ``latest-run`` directory.

    Returns:
        The prior non-empty run id, or ``None`` when the run never initialized
        W&B. Legacy IL runs are recognized from W&B's local directory name.

    Raises:
        ValueError: If a present ``wandb_run.json`` has an invalid schema.
    """

    root = Path(run_dir)
    identity_path = root / "wandb_run.json"
    if identity_path.is_file():
        payload = json.loads(identity_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"W&B identity must be a JSON object: {identity_path}")
        run_id = payload.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError(f"W&B identity has no non-empty run_id: {identity_path}")
        return run_id

    latest_run = root / "wandb" / "latest-run"
    if not latest_run.exists() and not latest_run.is_symlink():
        return None
    candidates = [latest_run.resolve(strict=False).name]
    candidates.extend(path.name for path in latest_run.glob("run-*.wandb"))
    for candidate in candidates:
        match = re.search(r"(?:offline-)?run-\d{8}_\d{6}-([A-Za-z0-9_-]+)$", candidate)
        if match is not None:
            return match.group(1)
        match = re.fullmatch(r"run-([A-Za-z0-9_-]+)\.wandb", candidate)
        if match is not None:
            return match.group(1)
    return None


def write_wandb_run_identity(
    run_dir: str | Path,
    logger: WandbLogger,
    *,
    mode: str,
    name: str,
) -> None:
    """Atomically persist the W&B identity needed for automatic resume.

    Args:
        run_dir: Training output directory receiving ``wandb_run.json``.
        logger: Initialized logger exposing backend-resolved identity fields.
        mode: Configured W&B mode such as ``online`` or ``offline``.
        name: Human-readable W&B run name.

    Returns:
        ``None`` after atomically replacing the identity file.
    """

    payload = {
        "mode": mode,
        "run_id": logger.run_id,
        "run_url": logger.run_url,
        "name": name,
        "project": logger.project,
        "entity": logger.entity,
    }
    path = Path(run_dir) / "wandb_run.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def to_loggable(value: MetricValue) -> float | int:
    """Convert a metric value to a JSON/CSV friendly scalar."""

    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return float(value.detach().float().mean().cpu())
        return float(value.detach().cpu().item())
    return value


class LocalMetricLogger:
    """Write macro metrics plus optional detailed step metrics."""

    def __init__(self, run_dir: str | Path) -> None:
        """Open a local metric store and recover any existing macro rows.

        Args:
            run_dir: Directory receiving ``metrics.json``, ``metrics.jsonl``,
                ``metrics.csv`` and the corresponding per-optimizer-step files.
                Each JSON row is a flat mapping with lifecycle, optimizer,
                and optional environment coordinates plus scalar metric
                names; tensor values are converted to scalars.
        """

        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.run_dir / "metrics.json"
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self.csv_path = self.run_dir / "metrics.csv"
        self.step_jsonl_path = self.run_dir / "metrics_steps.jsonl"
        self.step_csv_path = self.run_dir / "metrics_steps.csv"
        self._csv_fieldnames = self._read_csv_fieldnames(self.csv_path)
        self._step_csv_fieldnames = self._read_csv_fieldnames(self.step_csv_path)
        self._macro_rows: list[dict[str, LogRecordValue]] = self._read_macro_rows()
        if self._macro_rows:
            self._write_macro_snapshot()

    def log_metrics(
        self,
        metrics: Mapping[str, MetricValue],
        *,
        coordinates: LoggingCoordinates,
        context: Mapping[str, MetadataScalar] | None = None,
    ) -> None:
        """Append one neutral macro row with all available coordinates.

        Args:
            metrics: Scalar metrics emitted by training or evaluation.
            coordinates: Lifecycle, optimizer, and optional environment
                coordinates for exactly this event.
            context: Descriptive fields such as ``kind`` or ``workflow``.
                They are flattened beside metrics for file compatibility.
        """

        row: dict[str, LogRecordValue] = {
            **coordinates.as_mapping(),
            **{key: to_loggable(value) for key, value in metrics.items()},
            **dict(context or {}),
        }
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._macro_rows.append(row)
        self._write_macro_snapshot()
        self._append_csv(row, step_metrics=False)

    def log_evaluation(
        self,
        metrics: Mapping[str, MetricValue],
        *,
        metadata: Mapping[str, object],
        coordinates: LoggingCoordinates,
        context: Mapping[str, MetadataScalar] | None = None,
    ) -> None:
        """Persist aggregate evaluation metrics and per-episode metadata.

        Args:
            metrics: Scalar aggregate values such as reward and success rate.
            metadata: Evaluator-owned JSON-compatible metadata. Episode arrays
                must be stored under named fields such as
                ``episode_rewards`` and ``episode_successes``.
            coordinates: Lifecycle, optimizer, and environment coordinates for
                the evaluation event.
            context: Optional scalar event labels such as ``kind`` and
                ``workflow``.

        Returns:
            ``None`` after writing the macro row and one structured metadata
            record to ``evaluation_metadata.jsonl``.

        Raises:
            ValueError: If metadata contains a non-finite numeric scalar.
        """

        self.log_metrics(metrics, coordinates=coordinates, context=context)
        record = {
            "schema_version": 1,
            "coordinates": coordinates.as_mapping(),
            "metrics": {key: to_loggable(value) for key, value in metrics.items()},
            "metadata": _json_safe_metadata(metadata),
            "context": dict(context or {}),
        }
        path = self.run_dir / "evaluation_metadata.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def log_step_metrics(
        self,
        metrics: Mapping[str, MetricValue],
        *,
        coordinates: LoggingCoordinates,
        context: Mapping[str, MetadataScalar] | None = None,
    ) -> None:
        """Append one detailed optimizer/update row with neutral coordinates."""

        row: dict[str, LogRecordValue] = {
            **coordinates.as_mapping(),
            **{key: to_loggable(value) for key, value in metrics.items()},
            **dict(context or {}),
        }
        with self.step_jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._append_csv(row, step_metrics=True)

    def _append_csv(self, row: dict[str, LogRecordValue], *, step_metrics: bool) -> None:
        """Append a row to CSV, creating the header on first write."""

        path = self.step_csv_path if step_metrics else self.csv_path
        fieldnames = self._step_csv_fieldnames if step_metrics else self._csv_fieldnames
        if fieldnames is None:
            fieldnames = list(row.keys())
            if step_metrics:
                self._step_csv_fieldnames = fieldnames
            else:
                self._csv_fieldnames = fieldnames
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(row)
            return
        extra_keys = [key for key in row if key not in fieldnames]
        if extra_keys:
            fieldnames.extend(extra_keys)
            existing_rows: list[dict[str, LogRecordValue]] = []
            if path.exists():
                with path.open("r", encoding="utf-8", newline="") as f:
                    for value in csv.DictReader(f):
                        row_value = _parse_log_record(value)
                        if row_value is not None:
                            existing_rows.append(row_value)
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for existing in existing_rows:
                    writer.writerow(existing)
                writer.writerow(row)
            return
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)

    def _read_macro_rows(self) -> list[dict[str, LogRecordValue]]:
        """Read macro rows from JSONL/JSON without losing the longer history.

        Returns:
            A list of flat scalar mappings. Each mapping contains the persisted
            lifecycle, optimizer, and optional environment coordinate fields
            plus metric names;
            malformed or unreadable files produce an empty/fallback list.
        """

        jsonl_rows: list[dict[str, LogRecordValue]] = []
        if self.jsonl_path.is_file():
            try:
                with self.jsonl_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            row = _parse_log_record(json.loads(line))
                            if row is None:
                                jsonl_rows = []
                                break
                            jsonl_rows.append(row)
            except (OSError, json.JSONDecodeError):
                jsonl_rows = []
        if not self.json_path.is_file():
            return jsonl_rows
        try:
            with self.json_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            records = payload.get("records", []) if isinstance(payload, Mapping) else []
            json_rows = _parse_log_records(records)
            return jsonl_rows if len(jsonl_rows) > len(json_rows) else json_rows
        except (OSError, json.JSONDecodeError):
            return jsonl_rows

    def _write_macro_snapshot(self) -> None:
        """Rewrite the JSON snapshot with all rows and the latest row.

        The resulting mapping has ``records`` as a list of flat scalar metric
        mappings and ``latest`` as the final mapping in that list.
        """

        with self.json_path.open("w", encoding="utf-8") as f:
            json.dump(
                {"records": self._macro_rows, "latest": self._macro_rows[-1]},
                f,
                ensure_ascii=False,
                indent=2,
            )

    @staticmethod
    def _read_csv_fieldnames(path: Path) -> list[str] | None:
        """Read the first CSV header row, or return ``None`` if absent.

        Args:
            path: CSV file whose first row is expected to contain field names.

        Returns:
            A mutable list of column names, or ``None`` when the file does not
            exist or has no header row.
        """

        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            return next(reader, None)


def _parse_log_records(value: object) -> list[dict[str, LogRecordValue]]:
    """Parse a JSON record list, rejecting the whole snapshot if one row is invalid."""

    if not isinstance(value, list):
        return []
    records: list[dict[str, LogRecordValue]] = []
    for item in value:
        record = _parse_log_record(item)
        if record is None:
            return []
        records.append(record)
    return records


def _parse_log_record(value: object) -> dict[str, LogRecordValue] | None:
    """Narrow one deserialized flat logger record to supported scalar values."""

    if not isinstance(value, Mapping):
        return None
    record: dict[str, LogRecordValue] = {}
    for raw_key, raw_value in value.items():
        if not isinstance(raw_key, str):
            return None
        if raw_value is not None and not isinstance(raw_value, (float, int, str, bool)):
            return None
        record[raw_key] = raw_value
    return record


def _json_safe_metadata(value: object) -> object:
    """Convert evaluator metadata to finite JSON-compatible values."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("evaluation metadata contains a non-finite float.")
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_metadata(item) for item in value]
    raise TypeError(f"evaluation metadata contains unsupported value type {type(value).__name__}.")


class WandbLogger:
    """Thin optional wandb wrapper.

    The wrapper centralizes wandb calls so training code does not scatter remote
    logging side effects across the project.
    """

    def __init__(
        self,
        enabled: bool,
        init_kwargs: Mapping[str, object] | None = None,
        *,
        x_axis: LoggingAxis = "lifecycle_step",
    ) -> None:
        """Create an optional W&B run and register metric axis mappings.

        Args:
            enabled: Whether to import W&B and create a remote/offline run.
            init_kwargs: Optional flat mapping forwarded to ``wandb.init``;
                values are third-party configuration metadata rather than
                tensors or BatchDict fields.
        """

        self.enabled = enabled
        self.x_axis = parse_logging_axis(x_axis)
        self._run: Any | None = None
        self._wandb: Any | None = None
        self._finished = False
        self.last_artifact_records: dict[str, dict[str, str | int | None]] = {}
        if enabled:
            try:
                import wandb

                self._wandb = wandb
                self._run = self._wandb.init(**dict(init_kwargs or {}))
                self._run.define_metric("lifecycle_step")
                self._run.define_metric("optimizer_step")
                self._run.define_metric("environment_step")
                # The wildcard is deliberate: new namespaces automatically use
                # the selected axis without maintaining a fragile prefix list.
                self._run.define_metric("*", step_metric=x_axis)
            except BaseException:
                # ``wandb.init`` can create a run before metric registration
                # fails.  Finish that half-initialized run here because the
                # caller never receives a logger instance to clean up.
                self._finish_run()
                raise

    def log_metrics(
        self,
        metrics: Mapping[str, MetricValue],
        *,
        coordinates: LoggingCoordinates,
        context: Mapping[str, MetadataScalar] | None = None,
    ) -> None:
        """Log metrics and all coordinates using the configured W&B axis."""

        if not self.enabled or self._run is None:
            return
        payload = {
            **{key: to_loggable(value) for key, value in metrics.items()},
            **coordinates.as_mapping(),
            **dict(context or {}),
        }
        self._run.log(payload)

    def log_step_metrics(
        self,
        metrics: Mapping[str, MetricValue],
        *,
        coordinates: LoggingCoordinates,
        context: Mapping[str, MetadataScalar] | None = None,
    ) -> None:
        """Log detailed metrics through the same coordinate contract."""

        self.log_metrics(metrics, coordinates=coordinates, context=context)

    @property
    def run_id(self) -> str | None:
        """Return the active W&B run id when online/offline logging is enabled."""

        value = getattr(self._run, "id", None)
        return None if value is None else str(value)

    @property
    def run_url(self) -> str | None:
        """Return the active W&B run URL when the backend exposes one."""

        value = getattr(self._run, "url", None)
        return None if value is None else str(value)

    @property
    def project(self) -> str | None:
        """Return the backend-resolved W&B project name when available."""

        value = getattr(self._run, "project", None)
        return None if value is None else str(value)

    @property
    def entity(self) -> str | None:
        """Return the backend-resolved W&B entity name when available."""

        value = getattr(self._run, "entity", None)
        return None if value is None else str(value)

    def finish(self) -> None:
        """Finish the wandb run when enabled."""

        self._finish_run()

    def _finish_run(self) -> None:
        """Finish at most once, including a partially initialized run."""

        if self._finished:
            return
        self._finished = True
        if self._run is not None:
            self._run.finish()

    def log_artifacts(
        self,
        artifacts: Mapping[str, Path],
        *,
        coordinates: LoggingCoordinates,
        video_fps: int,
    ) -> dict[str, dict[str, str | int | None]]:
        """Upload evaluator MP4 artifacts to the active W&B run.

        Args:
            artifacts: Stable artifact names mapped to existing local files.
            coordinates: Neutral coordinates associated with the rollout.
            video_fps: Positive playback frame rate for W&B video objects.
        """

        self.last_artifact_records = {}
        if not self.enabled or self._run is None or self._wandb is None or not artifacts:
            return self.last_artifact_records
        payload: dict[str, object] = {}
        payload.update(coordinates.as_mapping())
        for name, path_value in artifacts.items():
            path = Path(path_value)
            if not path.is_file():
                raise FileNotFoundError(f"evaluation artifact does not exist: {path}")
            if path.suffix.lower() == ".mp4":
                payload[name] = self._wandb.Video(str(path), fps=video_fps, format="mp4")
                self.last_artifact_records[name] = {
                    "local_path": str(path),
                    "run_id": self.run_id,
                    "run_url": self.run_url,
                    **coordinates.as_mapping(),
                }
        if len(payload) > len(coordinates.as_mapping()):
            self._run.log(payload)
        return self.last_artifact_records

    def log_diagnostics(self, report: DiagnosticReport, artifacts: tuple[DiagnosticArtifact, ...], *, coordinates: LoggingCoordinates, options: PublicationOptions) -> str:
        """Publish bounded episode Table and optional budgeted evidence Artifact.

        Args: report: Finite scalar/episode evidence. artifacts: Actual saved local
            SHA/byte records. coordinates: Existing event axes. options: Upload budget.
        Returns: local_only, queued_offline or uploaded; online waits for SDK receipt.
            Disabled backend never imports SDK or creates another run.
        """
        if not self.enabled or self._run is None or self._wandb is None:
            return "local_only"
        columns = ["split", "episode_id", "env_id", "success", "primitive_return", "steps", "duration_s", "metrics_json", "counts_json", "missing_json"]
        rows = []
        primary = report.protocol.get("primary_split", "eval")
        ordered = sorted(report.episodes, key=lambda episode: episode.split != primary)
        for episode in ordered[:options.table_rows]:
            prefix = "eval/diagnostics/" + (episode.split + "/" if episode.split != "eval" else "")
            rows.append([episode.split, episode.episode_id, episode.env_id, episode.metrics.get(prefix + "outcome/success"), episode.metrics.get(prefix + "outcome/primitive_return"), episode.metrics.get(prefix + "outcome/steps"), episode.metrics.get(prefix + "outcome/duration"), json.dumps(dict(episode.metrics), sort_keys=True, allow_nan=False), json.dumps(dict(episode.counts), sort_keys=True), json.dumps(dict(episode.missing), sort_keys=True)])
        if rows:
            self._run.log({"eval/diagnostics/episodes": self._wandb.Table(columns=columns, data=rows), **coordinates.as_mapping()})
        eligible = tuple(item for item in artifacts if item.upload_eligible)
        if not options.upload_artifacts or sum(item.bytes for item in eligible) > options.max_upload_bytes or not eligible:
            return "local_only"
        artifact = self._wandb.Artifact(name="diagnostics-" + eligible[0].path.parent.name, type="diagnostic-evidence", metadata={**coordinates.as_mapping(), "file_sha256": {item.path.name: item.sha256 for item in eligible}})
        for item in eligible:
            artifact.add_file(str(item.path), name=item.path.name)
        receipt = self._run.log_artifact(artifact)
        mode = str(getattr(getattr(self._run, "settings", None), "mode", "offline"))
        if mode == "online":
            receipt.wait()
            return "uploaded"
        return "queued_offline"
