"""Independent standalone-evaluation output and immutable source provenance."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

from dp_modified.core.config import ConfigDict, apply_overrides, save_yaml_config
from dp_modified.core.file_integrity import sha256_file
from dp_modified.experiment.evaluation_execution import EvaluationExecution, evaluation_runtime_config
from dp_modified.experiment.evaluation_interventions import EvaluationIntervention, apply_evaluation_intervention
from dp_modified.core.types import MetadataScalar
from dp_modified.policy.protocols import EvaluationPolicy


@dataclass(frozen=True)
class EvaluationSource:
    """Source identity and explicit runtime choices for one standalone evaluation."""

    schema_version: int
    source_run_dir: str
    checkpoint_path: str
    checkpoint_sha256: str
    source_config_path: str | None
    source_config_sha256: str | None
    evaluation: str
    execution: EvaluationExecution
    overrides: tuple[str, ...]
    intervention: EvaluationIntervention = EvaluationIntervention()


def prepare_evaluation_output(
    *,
    source_run_dir: Path,
    checkpoint_path: Path,
    output_dir: Path,
    stored_config: ConfigDict | None,
    overrides: Sequence[str],
    evaluation: str,
    execution: EvaluationExecution,
    intervention: EvaluationIntervention = EvaluationIntervention(),
) -> Path:
    """Reserve a new evaluation directory and record its untouched source.

    Args:
        source_run_dir: Original run identity; no existing source file is changed.
        checkpoint_path: Existing original checkpoint, hashed without rewriting.
        output_dir: New destination; existing directories and symlinks are rejected.
        stored_config: Optional resolved source YAML, required only for native
            checkpoint reconstruction; portable state may be self-contained.
        overrides: Dotted evaluation/device/logging choices supplied by the user.
        evaluation: Requested validation, task, or all scope.
        execution: Saved construction settings or uncompiled inference.
        intervention: Explicit inference-only sampler/noise choice recorded
            separately from the original configuration and identity.

    Returns:
        Absolute new directory containing evaluation-source.json and, when the
        source config exists, evaluation-config.yaml. These are evaluation
        records, not training checkpoints or a replacement source run.
    """

    destination = output_dir.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Evaluation output directory already exists: {destination}")
    config_path = source_run_dir / "config.yaml"
    source = EvaluationSource(
        schema_version=1,
        source_run_dir=str(source_run_dir.resolve()),
        checkpoint_path=str(checkpoint_path.resolve()),
        checkpoint_sha256=sha256_file(checkpoint_path, label="evaluation source checkpoint"),
        source_config_path=str(config_path.resolve()) if config_path.is_file() else None,
        source_config_sha256=sha256_file(config_path, label="evaluation source config") if config_path.is_file() else None,
        evaluation=evaluation,
        execution=execution,
        overrides=tuple(overrides),
        intervention=intervention,
    )
    effective = None if stored_config is None else evaluation_runtime_config(
        apply_overrides(stored_config, list(overrides)), execution,
    )
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "evaluation-source.json").write_text(
        json.dumps(asdict(source), ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    if effective is not None:
        save_yaml_config(effective, destination / "evaluation-config.yaml")
    return destination


def record_evaluation_intervention(
    policy: EvaluationPolicy, intervention: EvaluationIntervention, output_dir: Path,
) -> dict[str, MetadataScalar]:
    """Apply an explicit intervention after strict load and persist provenance.

    Args: policy: Strictly loaded inference policy. intervention: Requested
        sampler/noise settings. output_dir: Independent evaluation destination.
    Returns: Scalar metadata for the evaluation result; empty for saved behavior.
        No training configuration, tensor state, or source artifact is rewritten.
    """
    metadata = apply_evaluation_intervention(policy, intervention)
    if metadata:
        (output_dir / "evaluation-intervention.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
    return metadata
