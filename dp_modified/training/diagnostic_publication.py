"""One evaluation publication outlet; local immutable evidence precedes optional W&B."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import TYPE_CHECKING

import numpy as np
import torch

from dp_modified.core.file_integrity import sha256_file
from dp_modified.core.specs import RobomimicShapeMeta
from dp_modified.core.types import EvalResult, MetadataScalar
from dp_modified.diagnostics.options import PublicationOptions
from dp_modified.diagnostics.types import DiagnosticArtifact, DiagnosticReport
from dp_modified.training.logging_types import LoggingCoordinates

if TYPE_CHECKING:
    from dp_modified.training.loggers import LocalMetricLogger, WandbLogger


def _json_text(value: object) -> str:
    """Serialize finite JSON-compatible value deterministically; return UTF-8 text."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: object) -> str:
    """Hash canonical JSON value using UTF-8 SHA256; return digest string."""
    return hashlib.sha256(_json_text(value).encode("utf-8")).hexdigest()


def _raw_json(value: object) -> object:
    """Convert recursively copied dataclass fields to finite JSON evidence.

    Args: value: Dataclass-derived mappings, sequences, arrays or JSON scalars.
    Returns: Equivalent JSON-compatible structure; arrays retain all raw values.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _raw_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_raw_json(item) for item in value]
    return value


def _production_provenance() -> dict[str, MetadataScalar]:
    """Read actual source revision, dirty state and complete Python source hash.

    Args: None. Returns: Truthful code identity; dirty source is never described
        as an exact clean commit. This only reads the owned repository tree.
    """
    repository = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted((repository / "dp_modified").rglob("*.py")):
        digest.update(path.relative_to(repository).as_posix().encode())
        digest.update(path.read_bytes())
    result: dict[str, MetadataScalar] = {"production_source_sha256": digest.hexdigest()}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository, check=True, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "dp_modified"], cwd=repository, check=True, capture_output=True, text=True).stdout
        result.update(production_revision=head, production_worktree_dirty=bool(dirty), production_revision_kind="base_revision_with_source_hash" if dirty else "clean_revision")
    except (OSError, subprocess.CalledProcessError):
        result.update(production_revision=None, production_revision_kind="source_hash_without_git")
    return result


def write_diagnostic_report(report: DiagnosticReport, run_dir: Path, coordinates: LoggingCoordinates, *, context: Mapping[str, MetadataScalar] | None = None) -> tuple[Path, tuple[DiagnosticArtifact, ...]]:
    """Write full episode summaries/samples, bounded traces and versioned manifest.

    Args: report: Typed finite diagnostics. run_dir: Existing owned run. coordinates:
        Existing log axes. context: Optional checkpoint/revision scalar provenance.
    Returns: Unique coordinate directory and SHA256/bytes for actual saved files.
        Resume uses next available sequence; existing evidence is never overwritten.
    """
    start = time.perf_counter()
    context = {**dict(context or {}), **_production_provenance()}
    base = run_dir / "diagnostics"
    base.mkdir(parents=True, exist_ok=True)
    prefix = f"l{coordinates.lifecycle_step}-o{coordinates.optimizer_step}-e{coordinates.environment_step}"
    sequence = 0
    while True:
        directory = base / f"{prefix}-eval{sequence:04d}"
        try:
            directory.mkdir()
            break
        except FileExistsError:
            sequence += 1
    episodes_path = directory / "episodes.jsonl"
    with episodes_path.open("w", encoding="utf-8") as handle:
        for episode in report.episodes:
            handle.write(_json_text(asdict(episode)) + "\n")
    definitions = [asdict(definition) for definition in report.definitions]
    (directory / "definitions.json").write_text(_json_text(definitions), encoding="utf-8")
    files = [episodes_path, directory / "definitions.json"]
    local_weight_paths: set[Path] = set()
    for evidence in report.tensor_evidence:
        if not evidence.name or Path(evidence.name).name != evidence.name:
            raise ValueError("diagnostic evidence name must be one filename component")
        tensor_path = directory / (evidence.name + ".pt")
        torch.save({"schema_version": 1, "tensors": dict(evidence.tensors), "policy_state": evidence.policy_state}, tensor_path)
        if evidence.policy_state is not None:
            local_weight_paths.add(tensor_path)
        metadata_path = directory / (evidence.name + ".json")
        metadata_path.write_text(_json_text({"schema_version": 1, "tensor_file": tensor_path.name, "tensor_file_sha256": sha256_file(tensor_path, label="diagnostic tensor evidence"), "metadata": dict(evidence.metadata), "policy_config": dict(evidence.policy_config), "model_spec": RobomimicShapeMeta(evidence.model_spec.observation, (evidence.model_spec.action_dim,)).to_mapping() if evidence.model_spec is not None else None}), encoding="utf-8")
        files.extend((tensor_path, metadata_path))
    for trace_index, trace in enumerate(report.traces):
        if not trace:
            continue
        path = directory / f"trace_{trace[0].split}_{trace[0].episode_id}_{trace[0].env_id}_{trace_index}.npz"
        action = np.stack([row.action for row in trace])
        requested_width = next((row.requested_action.size for row in trace if row.requested_action is not None), 0)
        requested = np.zeros((len(trace), requested_width), np.float32)
        for index, row in enumerate(trace):
            if row.requested_action is not None:
                if row.requested_action.size != requested_width:
                    raise ValueError("requested action dimension changed within episode")
                requested[index] = row.requested_action
        raw_path = path.with_suffix(".json")
        raw_path.write_text(_json_text({"schema_version": 1, "split": trace[0].split, "initial": _raw_json(asdict(report.trace_initials[trace_index])) if trace_index < len(report.trace_initials) else None, "steps": [_raw_json(asdict(row)) for row in trace]}), encoding="utf-8")
        files.append(raw_path)
        position_width = next((row.kinematics.position.size for row in trace if row.kinematics is not None), 0)
        position = np.zeros((len(trace), position_width), np.float64)
        rotation = np.zeros((len(trace), 3, 3), np.float64)
        for index, row in enumerate(trace):
            if row.kinematics is not None:
                position[index] = row.kinematics.position
                if row.kinematics.rotation is not None:
                    rotation[index] = row.kinematics.rotation
        np.savez_compressed(path, split=np.array([row.split for row in trace]), action=action, requested_action=requested, requested_action_valid=np.array([row.requested_action is not None for row in trace]), episode_id=np.array([row.episode_id for row in trace]), env_id=np.array([row.env_id for row in trace]), step=np.array([row.step for row in trace]), time_s=np.array([row.time_s for row in trace]), dt_s=np.array([row.dt_s for row in trace]), chunk_id=np.array([row.chunk_id for row in trace]), chunk_index=np.array([row.chunk_index for row in trace]), reward=np.array([row.reward for row in trace]), success=np.array([bool(row.success) for row in trace]), success_valid=np.array([row.success is not None for row in trace]), terminated=np.array([row.terminated for row in trace]), truncated=np.array([row.truncated for row in trace]), position=position, position_valid=np.array([row.kinematics is not None for row in trace]), rotation=rotation, rotation_valid=np.array([row.kinematics is not None and row.kinematics.rotation is not None for row in trace]))
        files.append(path)
    artifacts = tuple(DiagnosticArtifact(path, sha256_file(path, label="diagnostic evidence"), path.stat().st_size, upload_eligible=path not in local_weight_paths) for path in files)
    manifest = {
        "schema_version": 1,
        "coordinates": coordinates.as_mapping(),
        "coordinate_id": directory.name,
        "definitions_sha256": _digest(definitions),
        "protocol_sha256": _digest(dict(report.protocol)),
        "protocol": dict(report.protocol),
        "metrics": dict(report.metrics),
        "capabilities": report.capabilities,
        "missing_capabilities": dict(report.missing_capabilities),
        "trace_eligible_count": report.trace_eligible_count,
        "trace_selected_count": len(report.traces),
        "primary_split": report.protocol.get("primary_split", "eval"),
        "split_episode_counts": {split: sum(episode.split == split for episode in report.episodes) for split in ("eval", "train", "test")},
        "trace_splits": [initial.split for initial in report.trace_initials],
        "controller_action_dim": next((trace[0].action.size for trace in report.traces if trace), None),
        "requested_action_dim": next((row.requested_action.size for trace in report.traces for row in trace if row.requested_action is not None), None),
        "action_transform_id": report.protocol.get("action_transform_id", "identity_or_task_owned"),
        "source_checkpoint_sha256": (context or {}).get("source_checkpoint_sha256") or next((item.metadata.get("source_checkpoint_sha256") for item in report.tensor_evidence if item.metadata.get("source_checkpoint_sha256") is not None), None),
        "source_run_id": (context or {}).get("source_run_id"),
        "production_revision": (context or {}).get("production_revision"),
        "production_worktree_dirty": context.get("production_worktree_dirty"),
        "production_source_sha256": context.get("production_source_sha256"),
        "production_revision_kind": context.get("production_revision_kind"),
        "context": dict(context or {}),
        "files": [{"name": artifact.path.name, "sha256": artifact.sha256, "bytes": artifact.bytes, "status": artifact.status, "upload_eligible": artifact.upload_eligible} for artifact in artifacts],
        "publication_status": "local_only",
        "local_write_seconds": time.perf_counter() - start,
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(_json_text(manifest), encoding="utf-8")
    artifacts += (DiagnosticArtifact(manifest_path, sha256_file(manifest_path, label="diagnostic manifest"), manifest_path.stat().st_size),)
    return directory, artifacts


def publish_evaluation(result: EvalResult, local_logger: LocalMetricLogger, wandb_logger: WandbLogger | None, *, coordinates: LoggingCoordinates, context: Mapping[str, MetadataScalar] | None = None, options: PublicationOptions = PublicationOptions(), video_fps: int = 20, wandb_factory: Callable[[], WandbLogger] | None = None) -> Path | None:
    """Publish same result/coordinates locally, then optional existing W&B run.

    Args: result: Evaluator-owned finite scalar report. local_logger/wandb_logger:
        Existing centralized backends. coordinates/context: Existing event identity.
        options: Table rows and evidence upload budget.
    Returns: Local diagnostic directory, or None when diagnostics are disabled.
        Disk errors propagate; network errors preserve local failed publication state.
    """
    for key, value in result.metrics.items():
        if key.startswith("eval/diagnostics/") and isinstance(value, torch.Tensor) and value.numel() != 1:
            raise ValueError("diagnostic metrics require explicit scalar reduction")
    directory = None
    artifacts: tuple[DiagnosticArtifact, ...] = ()
    if result.diagnostics is not None:
        directory, artifacts = write_diagnostic_report(result.diagnostics, local_logger.run_dir, coordinates, context=context)
    local_logger.log_evaluation(result.metrics, metadata=result.metadata, coordinates=coordinates, context=context)
    if wandb_logger is not None and wandb_factory is not None:
        raise ValueError("publication accepts one existing or one owned backend")
    if wandb_logger is not None or wandb_factory is not None:
        publication: dict[str, object] = {"status": "local_only"}
        try:
            if wandb_factory is not None:
                wandb_logger = wandb_factory()
            assert wandb_logger is not None
            wandb_logger.log_metrics(result.metrics, coordinates=coordinates, context=context)
            wandb_logger.log_artifacts(result.artifacts, coordinates=coordinates, video_fps=video_fps)
            if result.diagnostics is not None:
                status = wandb_logger.log_diagnostics(result.diagnostics, artifacts, coordinates=coordinates, options=options)
                publication = {"status": status, "run_id": wandb_logger.run_id, "source_run_id": (context or {}).get("source_run_id"), "files": [{"name": artifact.path.name, "sha256": artifact.sha256, "status": status if artifact.upload_eligible else "local_only"} for artifact in artifacts]}
        except Exception as error:
            if directory is None:
                raise
            publication = {"status": "upload_failed", "error": type(error).__name__, "message": str(error)}
        finally:
            if wandb_factory is not None and wandb_logger is not None:
                wandb_logger.finish()
        if directory is not None:
            (directory / "publication.json").write_text(_json_text(publication), encoding="utf-8")
    return directory


def publish_standalone_evaluation(result: EvalResult, local_logger: LocalMetricLogger, *, config: Mapping[str, object] | None, coordinates: LoggingCoordinates, context: Mapping[str, MetadataScalar], checkpoint_path: Path | None = None) -> Path | None:
    """Publish standalone result into an independent optional evaluation W&B run.

    Args: result/local_logger: Existing evaluation/local outlet. config: Optional
        resolved run config. coordinates/context: Source checkpoint coordinates.
        checkpoint_path: Original read-only file for exact SHA provenance.
    Returns: Unique local evidence directory; source run is never resumed.
    """
    from dp_modified.diagnostics.options import diagnostic_mapping, parse_publication_options
    from dp_modified.training.loggers import WandbLogger, load_wandb_run_id
    logging = diagnostic_mapping((config or {}).get("logging"), "logging")
    raw_wandb = logging.get("wandb", False)
    settings = diagnostic_mapping(raw_wandb, "logging.wandb") if not isinstance(raw_wandb, bool) else {}
    enabled = raw_wandb if isinstance(raw_wandb, bool) else settings.get("enabled", False)
    source_run_dir = context.get("source_run_dir")
    source_directory = Path(source_run_dir) if isinstance(source_run_dir, str) else local_logger.run_dir
    source_run_id = context["source_run_id"] if "source_run_id" in context else load_wandb_run_id(source_directory)
    provenance = {**context, "source_run_id": source_run_id, "source_checkpoint_sha256": sha256_file(checkpoint_path, label="standalone source checkpoint") if checkpoint_path is not None else None}

    def create_backend() -> WandbLogger:
        """Create independent run after local evidence is durable; return backend."""
        kwargs: dict[str, object] = {"project": settings.get("project", logging.get("wandb_project", "diffusion_policy_modified")), "mode": settings.get("mode", logging.get("wandb_mode", "offline")), "name": local_logger.run_dir.name + "-standalone-evaluation", "dir": str(local_logger.run_dir), "config": {"source_run_id": provenance["source_run_id"], "source_checkpoint_sha256": provenance["source_checkpoint_sha256"], "workflow": context.get("workflow", "il"), "coordinates": coordinates.as_mapping()}}
        if settings.get("entity", logging.get("wandb_entity")) is not None:
            kwargs["entity"] = settings.get("entity", logging.get("wandb_entity"))
        return WandbLogger(True, kwargs)

    return publish_evaluation(result, local_logger, None, coordinates=coordinates, context=provenance, options=parse_publication_options(logging.get("diagnostics")), wandb_factory=create_backend if enabled else None)
