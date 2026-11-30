"""Unified checkpoint validation and task evaluation entry point."""

from __future__ import annotations

from dp_modified.diagnostics.options import diagnostic_mapping, parse_diagnostic_options
from dp_modified.training.diagnostic_publication import publish_standalone_evaluation
from dp_modified.training.evaluation_progress import run_evaluation_with_progress
from dp_modified.training.evaluation_artifacts import prepare_evaluation_output, record_evaluation_intervention

import argparse
from collections.abc import Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Sized, cast

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dp_modified.core.config import (
    ConfigDict,
    apply_overrides,
    load_yaml_config,
)
from dp_modified.core.policy_artifacts import (
    canonical_config_sha256,
    descriptor_from_mapping,
)
from dp_modified.core.types import ActionBatch, BatchDict, MetadataScalar, MetricValue, ObsBatch, ProgressUpdate
from dp_modified.experiment.bundle import ExperimentBundle
from dp_modified.experiment.factory import build_experiment
from dp_modified.experiment.evaluation_execution import EvaluationExecution, evaluation_runtime_config
from dp_modified.experiment.evaluation_interventions import EvaluationIntervention
from dp_modified.experiment.generation_contract import (
    validate_generation_contract,
)
from dp_modified.experiment.policy_config import parse_policy_build_config
from dp_modified.experiment.policy_artifacts import (
    build_portable_evaluation_runtime,
    config_signature,
    decode_policy_artifact,
    spec_signature,
    PortableEvaluationComponents,
)
from dp_modified.experiment.rl_factory import build_rl_evaluation_components
from dp_modified.rl.runtime.checkpoint import require_rl_payload
from dp_modified.tasks.robomimic_lowdim import relocate_evaluation_hdf5
from dp_modified.training.execution import RUNTIME_EXECUTION_KEYS, configure_execution, parse_execution_options
from dp_modified.training.checkpoint import load_checkpoint, validate_alignment_compatibility
from dp_modified.core.checkpoint_types import (
    CheckpointPayload,
    ILCheckpointPayload,
    RLFullCheckpoint,
    RLModelCheckpoint,
    RLCheckpointPayload,
)
from dp_modified.training.loggers import LocalMetricLogger
from dp_modified.training.logging_types import LoggingCoordinates
from dp_modified.training.options import TrainingRuntimeOptions
from dp_modified.diagnostics.action import trajectory_smoothness_metrics
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy
from dp_modified.policy.transfer import load_policy_transfer_state


_INFERENCE_RUNTIME_OVERRIDE_EXACT: frozenset[str] = frozenset(
    {
        "trainer.tqdm",
        "trainer.max_val_batches",
        "trainer.val_sample_batches",
        "trainer.batch_size",
        "trainer.console_metrics",
        "task.options.cache_in_memory",
    }
) | RUNTIME_EXECUTION_KEYS
_INFERENCE_RUNTIME_OVERRIDE_PREFIXES: tuple[str, ...] = ("evaluation.", "logging.")


def _batch_to_types(batch: BatchDict, device: torch.device) -> tuple[ObsBatch, ActionBatch]:
    """Convert a collated ``BatchDict`` to typed device tensors.

    Args:
        batch: Mapping with ``obs: dict[str, Tensor]`` where each tensor is
            ``(B,T_o,...)`` and ``action: Tensor`` shaped ``(B,T_p,D_a)``.
            Optional metadata is unused by offline validation.
        device: Destination device for float32 tensors.

    Returns:
        ``(ObsBatch, ActionBatch)`` preserving observation field names and
        yielding ``ActionBatch.action`` with shape ``(B,T_p,D_a)``.
    """

    obs_raw = batch["obs"]
    obs = {
        key: value.to(device=device, dtype=torch.float32, non_blocking=True)
        for key, value in obs_raw.items()
    }
    action = batch["action"].to(device=device, dtype=torch.float32, non_blocking=True)
    return ObsBatch(data=obs), ActionBatch(action=action)


def build_parser() -> argparse.ArgumentParser:
    """Build the evaluation CLI parser."""

    parser = argparse.ArgumentParser(description="Evaluate a dp_modified checkpoint.")
    parser.add_argument("--run-dir", type=Path, help="Source run containing config.yaml and checkpoints.")
    parser.add_argument("--checkpoint", help="Path to a checkpoint, or a filename under --run-dir/checkpoints.")
    parser.add_argument(
        "--robomimic-hdf5", type=Path,
        help="Local Robomimic HDF5 whose SHA-256 matches the saved dataset.",
    )
    parser.add_argument(
        "--evaluation",
        choices=("validation", "task", "all"),
        default="all",
        help="Run offline validation, environment task evaluation, or both.",
    )
    parser.add_argument("--set", action="append", default=[], dest="overrides", help="Override config value with key=value.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New evaluation directory; existing source files and checkpoint remain read-only.",
    )
    parser.add_argument(
        "--execution", choices=("saved", "eager"), default="saved",
        help="Use saved settings, or disable supported IL/SAC-Flow compilation and CUDA graphs while preserving checkpoint identity.",
    )
    parser.add_argument("--sampler", choices=("saved", "velocity_euler"), default="saved",
                        help="Explicit forward-only sampling intervention; requires task evaluation and a new output directory.")
    parser.add_argument("--sampling-noise-std", type=float, default=None,
                        help="SAC-Flow evaluation step-noise sigma; strict source loading precedes this inference-only change.")
    return parser


def _evaluation_precision_source(
    checkpoint: Mapping[str, object],
    run_config: Mapping[str, object] | None,
) -> dict[str, object]:
    """Select immutable checkpoint precision and reject conflicting run metadata.

    Args:
        checkpoint: Parsed payload whose resolved_config (RL) or config (IL)
            is authoritative when present. Missing precision means None; it
            must not silently acquire a boolean from the run directory.
        run_config: Optional adjacent configuration. Its precision must agree
            with embedded configuration; it is the fallback only when the
            checkpoint contains no embedded configuration.

    Returns:
        A detached top-level source mapping for precision validation. No Torch
        settings, source files, or output directories are changed.
    """
    embedded = checkpoint.get("resolved_config")
    if not isinstance(embedded, Mapping):
        embedded = checkpoint.get("config")
    if not isinstance(embedded, Mapping):
        return dict(run_config or {})
    source = dict(embedded)
    saved_precision = parse_execution_options(source).allow_tf32
    if run_config is not None and parse_execution_options(run_config).allow_tf32 != saved_precision:
        raise ValueError(
            "Run config trainer.allow_tf32 conflicts with the checkpoint's embedded precision setting."
        )
    return source


def main() -> None:
    """Evaluate a saved policy with optional isolated output and eager execution.

    Args:
        None; source, output directory, runtime overrides and execution mode
        are read from the command line. Source weights are never rewritten.

    Returns:
        None after publishing evaluation metrics and optional video artifacts.
    """

    parser = build_parser()
    args = parser.parse_args()
    run_dir = args.run_dir
    if run_dir is None:
        if args.checkpoint is None or args.output_dir is None:
            parser.error("Specify --run-dir, or supply both --checkpoint and --output-dir.")
        checkpoint_path = Path(args.checkpoint).resolve()
        run_dir = checkpoint_path.parent
        if run_dir.name == "checkpoints":
            run_dir = run_dir.parent
    else:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
        checkpoint_name = "last.pt" if args.checkpoint in {None, "last"} else args.checkpoint
        checkpoint_path = run_dir / "checkpoints" / checkpoint_name
    checkpoint = load_checkpoint(checkpoint_path)
    config_path = run_dir / "config.yaml"
    stored_config = load_yaml_config(config_path) if args.run_dir is not None and config_path.is_file() else None
    precision_source = _evaluation_precision_source(checkpoint, stored_config)
    saved_precision = parse_execution_options(precision_source).allow_tf32
    if parse_execution_options(apply_overrides(precision_source, args.overrides)).allow_tf32 != saved_precision:
        raise ValueError("Standalone evaluation preserves the saved trainer.allow_tf32 setting.")
    execution = cast(EvaluationExecution, args.execution)
    intervention = EvaluationIntervention(sampler=args.sampler, sampling_noise_std=args.sampling_noise_std)
    if intervention.active and (args.output_dir is None or args.evaluation != "task"):
        raise ValueError("Sampling interventions require --evaluation task and --output-dir.")
    output_dir = run_dir
    if args.output_dir is not None:
        output_dir = prepare_evaluation_output(
            source_run_dir=run_dir,
            checkpoint_path=checkpoint_path,
            output_dir=args.output_dir,
            stored_config=stored_config,
            overrides=args.overrides,
            evaluation=args.evaluation,
            execution=execution,
            intervention=intervention,
        )
    if (
        checkpoint.get("workflow") == "rl"
        and _uses_non_task_environment(precision_source)
        and "policy_artifact" in checkpoint
    ):
        if args.robomimic_hdf5 is not None:
            parser.error("--robomimic-hdf5 requires a Robomimic checkpoint.")
        _validate_non_task_registered_artifact(precision_source, checkpoint)
        if stored_config is not None:
            _validate_non_task_registered_artifact(stored_config, checkpoint)
        _validate_inference_runtime_overrides(args.overrides, device_key="collector.device")
        config = apply_overrides(precision_source, args.overrides)
        _evaluate_rl_checkpoint(
            config,
            cast(RLCheckpointPayload, checkpoint),
            output_dir,
            args.evaluation,
            allow_non_task_registered_artifact=True,
            checkpoint_path=checkpoint_path,
            source_run_dir=run_dir,
            execution=execution,
            intervention=intervention,
        )
        return
    if "policy_artifact" in checkpoint:
        _evaluate_portable_checkpoint(
            stored_config,
            checkpoint,
            output_dir,
            args.evaluation,
            args.overrides,
            robomimic_hdf5=args.robomimic_hdf5,
            checkpoint_path=checkpoint_path,
            source_run_dir=run_dir,
            execution=execution,
            intervention=intervention,
        )
        return
    if checkpoint["workflow"] == "rl":
        if args.robomimic_hdf5 is not None:
            parser.error("--robomimic-hdf5 requires a registered Robomimic policy artifact.")
        source_config = precision_source
        if not source_config:
            raise FileNotFoundError(f"RL checkpoint has no embedded or adjacent config: {config_path}")
        if stored_config is not None:
            for section in ("algorithm", "environment", "horizon"):
                if stored_config.get(section) != source_config.get(section):
                    raise ValueError(f"Run config {section} conflicts with the checkpoint.")
        _validate_inference_runtime_overrides(args.overrides, device_key="collector.device")
        _evaluate_rl_checkpoint(
            apply_overrides(source_config, args.overrides),
            cast(RLCheckpointPayload, checkpoint), output_dir, args.evaluation,
            checkpoint_path=checkpoint_path, source_run_dir=run_dir, execution=execution,
            intervention=intervention,
        )
        return

    if stored_config is None:
        embedded = checkpoint.get("config")
        if not isinstance(embedded, dict):
            raise FileNotFoundError(f"IL checkpoint has no embedded or adjacent config: {config_path}")
        stored_config = embedded
    _validate_nonportable_il_run_config(checkpoint, stored_config)
    _validate_inference_runtime_overrides(args.overrides)
    config = apply_overrides(stored_config, args.overrides)
    if args.robomimic_hdf5 is not None:
        task = config["task"]
        task["options"] = relocate_evaluation_hdf5(task["type"], task["options"], args.robomimic_hdf5)
    il_checkpoint = cast(ILCheckpointPayload, checkpoint)
    validate_alignment_compatibility(config, il_checkpoint.get("config"))
    runtime = TrainingRuntimeOptions.from_config(config)
    device = runtime.trainer.device
    configure_execution(runtime.trainer.execution)
    bundle = build_experiment(evaluation_runtime_config(config, execution), output_dir=output_dir, device=device)
    policy = bundle.policy
    policy_config = parse_policy_build_config(config, required=True)
    if policy_config is None:
        raise AssertionError("required shared policy configuration unexpectedly parsed as None")
    state_key = "policy_state"
    if bool(config.get("trainer", {}).get("use_ema", False)) and il_checkpoint.get("ema_policy_state") is not None:
        state_key = "ema_policy_state"
    policy_state = (
        il_checkpoint["policy_state"]
        if state_key == "policy_state"
        else il_checkpoint["ema_policy_state"]
    )
    if policy_state is None:
        raise ValueError(f"IL checkpoint is missing requested {state_key} state.")
    load_policy_transfer_state(policy, policy_config, policy_state, strict=True)
    intervention_metadata = record_evaluation_intervention(policy, intervention, output_dir)
    policy.eval()


    logger = LocalMetricLogger(output_dir)
    if args.evaluation in {"task", "all"}:
        if bundle.evaluator is None:
            raise ValueError("Task evaluation requested, but evaluation.enabled is false.")
        progress = tqdm(
            total=getattr(bundle.evaluator, "progress_total", None),
            desc="standalone rollout",
            disable=not runtime.trainer.tqdm,
            dynamic_ncols=True,
            unit="step",
        )

        def update_progress(update: ProgressUpdate) -> None:
            progress.update(update.advance)
            progress.set_postfix(**update.fields)

        try:
            result = run_evaluation_with_progress(
                bundle.evaluator, policy,
                run_dir=logger.run_dir, coordinates=_il_coordinates(il_checkpoint),
                epoch=None,
                progress=update_progress if runtime.trainer.tqdm else None,
            )
        finally:
            progress.close()
        result.metadata.update(intervention_metadata)
        metrics: dict[str, MetricValue] = dict(result.metrics)
        publish_standalone_evaluation(
            result, logger, config=config, checkpoint_path=checkpoint_path,
            coordinates=_il_coordinates(il_checkpoint),
            context={"kind": "standalone_task_evaluation", "source_run_dir": str(run_dir.resolve()), "execution": execution},
        )
        print(f"Finished task evaluation for: {output_dir}")

    if args.evaluation in {"validation", "all"}:
        dataset = (
            bundle.val_dataset
            if len(cast(Sized, bundle.val_dataset)) > 0
            else bundle.train_dataset
        )
        dataloader = DataLoader(
            dataset,
            batch_size=runtime.trainer.batch_size,
            shuffle=False,
            num_workers=0,
        )
        max_val_batches = runtime.trainer.max_val_batches
        total = len(dataloader) if max_val_batches is None else min(len(dataloader), max_val_batches)
        val_iterable = dataloader if max_val_batches is None else islice(dataloader, total)
        progress = tqdm(
            val_iterable,
            total=total,
            desc="standalone validation",
            disable=not runtime.trainer.tqdm,
            dynamic_ncols=True,
        )
        rows: list[dict[str, MetricValue]] = []
        context: dict[str, MetadataScalar] = {"kind": "standalone_validation"}
        sample_batches = 0
        val_sample_batches = runtime.trainer.val_sample_batches
        try:
            with torch.no_grad():
                for batch_idx, batch in enumerate(progress):
                    obs, action = _batch_to_types(batch, device)
                    loss_output = policy.compute_loss(obs, action)
                    row: dict[str, MetricValue] = dict(loss_output.metrics)
                    context.update(loss_output.metadata)
                    row["eval/loss"] = loss_output.loss.detach()
                    if batch_idx < val_sample_batches:
                        action_output = policy.predict_action(obs)
                        mse = torch.nn.functional.mse_loss(action_output.action_pred, action.action)
                        row.update(action_output.metrics)
                        context.update(action_output.metadata)
                        row["eval/action_mse"] = mse.detach()
                        row.update(
                            trajectory_smoothness_metrics(
                                action_output.action_pred,
                                action.action,
                                prefix="eval",
                            )
                        )
                        sample_batches += 1
                    rows.append(row)
                    progress.set_postfix(loss=f"{float(loss_output.loss.detach().cpu()):.4f}")
        finally:
            progress.close()
        metrics = _average_metrics(rows)
        metrics["eval/batches"] = len(rows)
        metrics["eval/sample_batches"] = sample_batches
        logger.log_metrics(
            metrics,
            coordinates=_il_coordinates(il_checkpoint),
            context=context,
        )
        print(f"Finished validation for: {output_dir}")


def _average_metrics(rows: list[dict[str, MetricValue]]) -> dict[str, MetricValue]:
    """Average numeric metrics after tensors are reduced to scalar values."""

    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in rows:
        for key, value in row.items():
            if isinstance(value, torch.Tensor):
                value = float(value.detach().float().mean().cpu())
            if isinstance(value, (float, int)):
                totals[key] = totals.get(key, 0.0) + float(value)
                counts[key] = counts.get(key, 0) + 1
    averaged: dict[str, MetricValue] = {key: totals[key] / counts[key] for key in totals}
    return averaged


def _il_coordinates(checkpoint: ILCheckpointPayload) -> LoggingCoordinates:
    """Return standalone IL coordinates from a checkpoint payload."""

    return LoggingCoordinates(
        lifecycle_step=int(checkpoint.get("epoch", 0)),
        optimizer_step=int(checkpoint.get("global_step", 0)),
        environment_step=None,
    )


def _portable_coordinates(checkpoint: CheckpointPayload, workflow: str) -> LoggingCoordinates:
    """Return standalone coordinates for an artifact-backed checkpoint."""

    if workflow == "il":
        return _il_coordinates(cast(ILCheckpointPayload, checkpoint))
    rl_checkpoint = cast(RLCheckpointPayload, checkpoint)
    if rl_checkpoint["checkpoint_kind"] == "model":
        model_checkpoint = cast(RLModelCheckpoint, rl_checkpoint)
        lifecycle_step = model_checkpoint["run_steps"]
        optimizer_step = model_checkpoint["update_steps"]
    else:
        full_checkpoint = cast(RLFullCheckpoint, rl_checkpoint)
        progress = full_checkpoint["runtime_state"]["progress"]
        lifecycle_step = progress["run_steps"]
        optimizer_step = progress["update_steps"]
    return LoggingCoordinates(
        lifecycle_step=lifecycle_step,
        optimizer_step=optimizer_step,
        environment_step=_rl_checkpoint_env_steps(rl_checkpoint),
    )


def _evaluate_portable_checkpoint(
    run_config: ConfigDict | None,
    checkpoint: CheckpointPayload,
    run_dir: Path,
    evaluation: str,
    overrides: list[str],
    *,
    robomimic_hdf5: Path | None = None,
    checkpoint_path: Path | None = None,
    source_run_dir: Path | None = None,
    execution: EvaluationExecution = "saved",
    intervention: EvaluationIntervention = EvaluationIntervention(),
) -> None:
    """Evaluate a portable artifact with workflow-owned evaluation semantics.

    Args:
        run_config: Optional saved run config used for compatibility validation.
        checkpoint: Complete portable policy payload.
        run_dir: Destination for evaluation metrics and videos.
        evaluation: validation, task, or all; all selects available RL task
            evaluation because RL artifacts have no IL validation dataset.
        overrides: Runtime evaluation/device overrides only.
        checkpoint_path: Optional original artifact path for diagnostics provenance.
        source_run_dir: Original run for W&B identity and read-only provenance.
        execution: Saved execution settings or explicitly uncompiled evaluation.
        intervention: Inference-only process change applied after strict loading.
        robomimic_hdf5: Local file matching the archived HDF5 digest.

    Returns:
        None after writing local evaluation metrics and artifacts.
    """

    shared_overrides = [override for override in overrides if override.split("=", 1)[0].startswith(("evaluation.diagnostics.", "logging.")) or override.split("=", 1)[0] in RUNTIME_EXECUTION_KEYS]
    components = decode_policy_artifact(checkpoint, runtime_overrides=[override for override in overrides if override not in shared_overrides])
    if run_config is not None:
        _validate_portable_run_config(run_config, components)
    execution_source = run_config if run_config is not None else _evaluation_precision_source(checkpoint, None)
    publication_config = apply_overrides(execution_source, shared_overrides)
    configure_execution(parse_execution_options(publication_config))
    workflow = components.spec.source_workflow
    if workflow == "rl" and evaluation == "all":
        evaluation = "task"
    if workflow == "rl" and evaluation != "task":
        raise ValueError("RL portable evaluation supports only --evaluation task.")
    device = torch.device(components.options.device)
    runtime = build_portable_evaluation_runtime(
        components,
        output_dir=run_dir,
        device=device,
        diagnostic_options=parse_diagnostic_options(diagnostic_mapping(publication_config.get("evaluation"), "evaluation").get("diagnostics")),
        execution=execution,
        robomimic_hdf5=robomimic_hdf5,
    )
    intervention_metadata = record_evaluation_intervention(runtime.policy, intervention, run_dir)
    logger = LocalMetricLogger(run_dir)
    coordinates = _portable_coordinates(checkpoint, workflow)
    if evaluation == "validation":
        if workflow != "il":
            raise ValueError("RL portable evaluation has no IL dataset validation path.")
        if run_config is None:
            raise ValueError("portable IL validation requires run-dir config for dataset construction.")
        validation_config = apply_overrides(run_config, overrides)
        validation_runtime = TrainingRuntimeOptions.from_config(validation_config)
        bundle = build_experiment(
            evaluation_runtime_config(validation_config, execution),
            output_dir=run_dir,
            device=device,
        )
        _run_validation(
            policy=runtime.policy,
            bundle=bundle,
            runtime=validation_runtime,
            logger=logger,
            coordinates=coordinates,
        )
        print(f"Finished validation for: {run_dir}")
        return
    result = run_evaluation_with_progress(runtime.evaluator, runtime.policy, run_dir=logger.run_dir, coordinates=coordinates, epoch=coordinates.lifecycle_step)
    result.metadata.update(intervention_metadata)
    publish_standalone_evaluation(
        result, logger, config=publication_config, checkpoint_path=checkpoint_path,
        coordinates=coordinates,
        context={"kind": f"standalone_{workflow}_task_evaluation", "workflow": workflow,
                 "source_run_dir": str((source_run_dir or run_dir).resolve()), "execution": execution},
    )
    print(f"Finished portable task evaluation for: {run_dir} workflow={workflow}")
    if evaluation == "all":
        if workflow != "il":
            raise ValueError("RL portable evaluation has no validation path for --evaluation all.")
        if run_config is None:
            raise ValueError("portable IL --evaluation all requires run-dir config for validation.")
        validation_config = apply_overrides(run_config, overrides)
        validation_runtime = TrainingRuntimeOptions.from_config(validation_config)
        bundle = build_experiment(evaluation_runtime_config(validation_config, execution), output_dir=run_dir, device=device)
        _run_validation(
            policy=runtime.policy,
            bundle=bundle,
            runtime=validation_runtime,
            logger=logger,
            coordinates=coordinates,
        )
        print(f"Finished validation for: {run_dir}")


def _validate_portable_run_config(
    run_config: ConfigDict,
    components: PortableEvaluationComponents,
) -> None:
    """Reject a run directory whose policy/task identity differs from a checkpoint.

    Args:
        run_config: Resolved configuration saved beside the checkpoint.
        components: Codec-validated portable checkpoint description.

    Returns:
        ``None`` after exact canonical identity comparison.

    Raises:
        ValueError: If the run config cannot be parsed in the checkpoint
            workflow or its canonical policy/task signature differs.
    """

    expected = config_signature(run_config, workflow=components.spec.source_workflow)
    actual = spec_signature(components.spec)
    if expected != actual:
        raise ValueError(
            "portable checkpoint/run-dir config canonical policy/task signature mismatch."
        )


def _validate_nonportable_il_run_config(
    checkpoint: CheckpointPayload,
    run_config: Mapping[str, object],
) -> None:
    """Validate the immutable run contract before rebuilding a native IL policy.

    Args:
        checkpoint: Schema-validated non-portable checkpoint payload loaded by
            the unified evaluation entry point.
        run_config: Resolved ``config.yaml`` stored at the checkpoint run root.

    Returns:
        ``None`` after the embedded and stored generation contracts agree.

    Raises:
        ValueError: If the payload is not IL or its embedded config is absent
            or differs from the run config in any immutable generation field.
    """

    if checkpoint.get("workflow") != "il":
        raise ValueError("non-portable IL run-contract validation requires an IL checkpoint.")
    validate_generation_contract(checkpoint.get("config"), run_config)


def _validate_inference_runtime_overrides(overrides: Sequence[str], *, device_key: str = "trainer.device") -> None:
    """Reject CLI overrides that could change the saved policy or task.

    Args:
        overrides: Dotted ``key=value`` CLI overrides supplied to unified eval.
            The allowlist covers device, validation batching/progress, task
            cache, evaluation settings, and logging settings only.

    Returns:
        ``None`` when every override is an inference-runtime control.

    Raises:
        ValueError: If an override is malformed or targets model, process,
            horizon, task semantics, training state, or another non-runtime
            field.
    """

    for raw_override in overrides:
        if "=" not in raw_override:
            raise ValueError(f"Override must use key=value format, got {raw_override!r}.")
        key = raw_override.split("=", 1)[0].strip()
        if not key:
            raise ValueError(f"Override key must not be empty: {raw_override!r}.")
        if key == device_key or key in _INFERENCE_RUNTIME_OVERRIDE_EXACT or key.startswith(
            _INFERENCE_RUNTIME_OVERRIDE_PREFIXES
        ):
            continue
        raise ValueError(
            "Evaluation accepts only runtime overrides; "
            f"got non-runtime key {key!r}."
        )


def _run_validation(
    *,
    policy: VisuomotorPolicy,
    bundle: ExperimentBundle,
    runtime: TrainingRuntimeOptions,
    logger: LocalMetricLogger,
    coordinates: LoggingCoordinates,
) -> None:
    """Run bounded IL validation with a codec-built shared Actor policy."""

    dataset = bundle.val_dataset if len(cast(Sized, bundle.val_dataset)) > 0 else bundle.train_dataset
    dataloader = DataLoader(dataset, batch_size=runtime.trainer.batch_size, shuffle=False, num_workers=0)
    max_val_batches = runtime.trainer.max_val_batches
    total = len(dataloader) if max_val_batches is None else min(len(dataloader), max_val_batches)
    val_iterable = dataloader if max_val_batches is None else islice(dataloader, total)
    rows: list[dict[str, MetricValue]] = []
    context: dict[str, MetadataScalar] = {"kind": "standalone_validation"}
    sample_batches = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_iterable):
            obs, action = _batch_to_types(batch, runtime.trainer.device)
            loss_output = policy.compute_loss(obs, action)
            row: dict[str, MetricValue] = dict(loss_output.metrics)
            context.update(loss_output.metadata)
            row["eval/loss"] = loss_output.loss.detach()
            if batch_idx < runtime.trainer.val_sample_batches:
                action_output = policy.predict_action(obs)
                row["eval/action_mse"] = torch.nn.functional.mse_loss(action_output.action_pred, action.action).detach()
                row.update(
                    trajectory_smoothness_metrics(
                        action_output.action_pred,
                        action.action,
                        prefix="eval",
                    )
                )
                row.update(action_output.metrics)
                context.update(action_output.metadata)
                sample_batches += 1
            rows.append(row)
    metrics: dict[str, MetricValue] = _average_metrics(rows)
    metrics["eval/batches"] = len(rows)
    metrics["eval/sample_batches"] = sample_batches
    logger.log_metrics(metrics, coordinates=coordinates, context=context)


def _evaluate_rl_checkpoint(
    config: ConfigDict,
    checkpoint: RLCheckpointPayload,
    run_dir: Path,
    evaluation: str,
    *,
    allow_non_task_registered_artifact: bool = False,
    checkpoint_path: Path | None = None,
    source_run_dir: Path | None = None,
    execution: EvaluationExecution = "saved",
    intervention: EvaluationIntervention = EvaluationIntervention(),
) -> None:
    """Dispatch an RL model/full-state checkpoint to actor-only evaluation.

    Args:
        config: Resolved evaluation configuration with original policy identity.
        checkpoint: Schema-validated RL state; replay and optimizer are unused.
        run_dir: Destination for metrics and videos.
        evaluation: Task/all; validation is rejected for RL.
        allow_non_task_registered_artifact: Descriptor already verified by CLI.
        checkpoint_path: Source weight path used for provenance hashing.
        source_run_dir: Original run containing the source W&B identity.
        execution: Saved execution or explicit uncompiled inference.
        intervention: Explicit process intervention after strict actor loading.

    Returns:
        None after publishing the task-owned reward and success measurements.
    """

    require_rl_payload(checkpoint)
    kind = checkpoint.get("checkpoint_kind")
    if kind not in {"model", "full_state"}:
        raise ValueError(f"unsupported RL checkpoint_kind {kind!r}.")
    policy_state = checkpoint.get("policy_state")
    if not isinstance(policy_state, dict):
        raise ValueError("RL checkpoint is missing policy_state.")
    if evaluation == "validation":
        raise ValueError("RL standalone evaluation has no IL dataset validation path.")
    configure_execution(parse_execution_options(config))
    options, policy, evaluator = build_rl_evaluation_components(
        config,
        policy_state=policy_state,
        run_dir=run_dir,
        algorithm_type=str(checkpoint["algorithm"]),
        allow_non_task_registered_artifact=allow_non_task_registered_artifact,
        execution=execution,
    )
    intervention_metadata = record_evaluation_intervention(policy, intervention, run_dir)
    logger = LocalMetricLogger(run_dir)
    env_steps = _rl_checkpoint_env_steps(checkpoint)
    if checkpoint["checkpoint_kind"] == "model":
        model_checkpoint = cast(RLModelCheckpoint, checkpoint)
        lifecycle_step = model_checkpoint["run_steps"]
        optimizer_step = model_checkpoint["update_steps"]
    else:
        full_checkpoint = cast(RLFullCheckpoint, checkpoint)
        progress = full_checkpoint["runtime_state"]["progress"]
        lifecycle_step = progress["run_steps"]
        optimizer_step = progress["update_steps"]
    result = run_evaluation_with_progress(evaluator, policy, run_dir=logger.run_dir,
        coordinates=LoggingCoordinates(lifecycle_step, optimizer_step, env_steps))
    result.metadata.update(intervention_metadata)
    publish_standalone_evaluation(
        result, logger, config=config, checkpoint_path=checkpoint_path,
        coordinates=LoggingCoordinates(
            lifecycle_step=lifecycle_step,
            optimizer_step=optimizer_step,
            environment_step=env_steps,
        ),
        context={"kind": "standalone_rl_task_evaluation", "workflow": "rl",
                 "source_run_dir": str((source_run_dir or run_dir).resolve()), "execution": execution},
    )
    print(f"Finished RL task evaluation for: {run_dir} algorithm={options.algorithm_type}")


def _rl_checkpoint_env_steps(checkpoint: RLCheckpointPayload) -> int:
    """Read the environment coordinate from a model or full RL checkpoint.

    Args:
        checkpoint: Valid schema-2 RL checkpoint. Actor-only model checkpoints
            store ``env_steps`` at top level; full-state checkpoints store it
            under ``runtime_state.progress``.

    Returns:
        Non-negative environment-step coordinate for standalone metric logging.

    Raises:
        ValueError: If the checkpoint kind's progress coordinate is absent or
            invalid.
    """

    env_steps = checkpoint.get("env_steps")
    if isinstance(env_steps, int) and env_steps >= 0:
        return env_steps
    runtime_state = checkpoint.get("runtime_state")
    progress = runtime_state.get("progress") if isinstance(runtime_state, dict) else None
    env_steps = progress.get("env_steps") if isinstance(progress, dict) else None
    if not isinstance(env_steps, int) or env_steps < 0:
        raise ValueError("RL checkpoint is missing a valid environment-step coordinate.")
    return env_steps


def _uses_non_task_environment(config: ConfigDict) -> bool:
    """Return whether an RL run uses a direct environment instead of a task."""

    environment = config.get("environment")
    return isinstance(environment, dict) and environment.get("type") != "task"


def _validate_non_task_registered_artifact(
    config: ConfigDict,
    checkpoint: CheckpointPayload,
) -> None:
    """Validate the SAC-Flow descriptor before direct-Gym config fallback."""

    descriptor = descriptor_from_mapping(checkpoint.get("policy_artifact"))
    if (descriptor.schema_version, descriptor.codec) != (2, "sac_flow_actor"):
        raise ValueError("direct Gym evaluation requires a registered SAC-Flow actor artifact.")
    if descriptor.config_key != "resolved_config":
        raise ValueError("direct Gym SAC-Flow artifact must select resolved_config.")
    if canonical_config_sha256(config) != descriptor.config_sha256:
        raise ValueError("direct Gym run config does not match the checkpoint artifact hash.")
    if descriptor.state_paths != {"online": "policy_state.policy"}:
        raise ValueError("direct Gym SAC-Flow artifact has invalid state paths.")


if __name__ == "__main__":
    main()
