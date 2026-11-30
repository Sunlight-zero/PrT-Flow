"""Validated runtime options consumed by the shared trainer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import torch

from dp_modified.training.logging_types import LoggingAxis, parse_logging_axis
from dp_modified.training.execution import RuntimeExecutionOptions, parse_execution_options
from dp_modified.core.config_values import config_float, config_int
from dp_modified.training.seeding import validate_seed
from dp_modified.diagnostics.options import PublicationOptions, parse_diagnostic_options, parse_publication_options
from dp_modified.diagnostics.types import DiagnosticOptions
from dp_modified.experiment.evaluation_interventions import parse_evaluation_sampling_modes


@dataclass(frozen=True)
class TrainerOptions:
    """Optimization, dataloader, validation, and resume settings.

    ``max_global_steps`` is an optional cumulative optimizer-update budget.
    ``None`` retains the legacy per-epoch behavior; a positive value stops the
    shared trainer once ``global_step`` reaches that value.
    """

    device: torch.device
    seed: int = 42
    deterministic: bool = True
    epochs: int = 1
    batch_size: int = 8
    max_train_steps: int | None = None
    max_global_steps: int | None = None
    max_val_batches: int | None = None
    val_sample_batches: int = 1
    num_workers: int = 0
    val_num_workers: int = 0
    persistent_workers: bool = True
    prefetch_factor: int = 2
    pin_memory: bool = False
    shuffle: bool = True
    lr: float = 1.0e-4
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 1.0e-6
    eps: float = 1.0e-8
    lr_scheduler: Literal["none", "cosine"] = "none"
    lr_warmup_steps: int = 0
    use_ema: bool = False
    val_every: int = 1
    sample_every: int = 1
    checkpoint_every: int = 0
    tqdm: bool = True
    console_metrics: bool = False
    resume_from: Path | None = None
    execution: RuntimeExecutionOptions = RuntimeExecutionOptions()


@dataclass(frozen=True)
class EvaluationOptions:
    """Periodic environment-evaluation scheduling and monitor settings."""

    enabled: bool = False
    rollout_every: int = 0
    monitor_key: str = "eval/reward"
    video_fps: int = 20
    diagnostics: DiagnosticOptions = DiagnosticOptions()
    sampling_modes: tuple[str, ...] = ("finite_map",)


@dataclass(frozen=True)
class CheckpointOptions:
    """Checkpoint formats, payload depth, and top-k retention policy."""

    formats: tuple[str, ...] = ("pt",)
    topk_k: int = 5
    topk_mode: Literal["max", "min"] = "max"


@dataclass(frozen=True)
class EmaOptions:
    """Warmup EMA schedule parameters."""

    update_after_step: int = 0
    inv_gamma: float = 1.0
    power: float = 0.75
    min_value: float = 0.0
    max_value: float = 0.9999


@dataclass(frozen=True)
class WandbOptions:
    """Optional W&B backend settings."""

    enabled: bool = False
    mode: str = "offline"
    project: str = "diffusion_policy_modified"
    group: str | None = None
    run_id: str | None = None
    resume: str | None = None


@dataclass(frozen=True)
class TrainingRuntimeOptions:
    """All typed settings needed after experiment construction."""

    trainer: TrainerOptions
    evaluation: EvaluationOptions
    checkpoint: CheckpointOptions
    ema: EmaOptions
    wandb: WandbOptions
    logging_axis: LoggingAxis
    diagnostic_publication: PublicationOptions = PublicationOptions()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> TrainingRuntimeOptions:
        """Validate raw runtime mappings and build typed option dataclasses.

        Args:
            config: Mapping containing ``trainer``, ``evaluation``,
                ``checkpoint.topk``, ``ema``, and ``logging.wandb`` sections.
                ``trainer.max_global_steps`` is nullable and, when present,
                must be positive.

        Returns:
            Immutable options whose ``trainer`` contains a ``torch.device``,
            optimizer values, dataloader limits, and resume path; evaluation,
            checkpoint, EMA, and W&B mappings are represented by their
            corresponding dataclasses.
        """

        trainer = _section(config, "trainer")
        evaluation = _section(config, "evaluation")
        evaluation_options = _section(evaluation, "options")
        checkpoint = _section(config, "checkpoint")
        topk = _section(checkpoint, "topk")
        ema = _section(config, "ema")
        logging = _section(config, "logging")
        logging_axis = parse_logging_axis(logging.get("x_axis", "lifecycle_step"))
        if logging_axis == "environment_step":
            raise ValueError("IL logging.x_axis='environment_step' is unsupported: IL has no environment step.")
        wandb_value = logging.get("wandb", {})
        wandb = {} if isinstance(wandb_value, bool) else _as_mapping(wandb_value, "logging.wandb")

        scheduler = str(trainer.get("lr_scheduler", "none"))
        if scheduler not in {"none", "cosine"}:
            raise ValueError("trainer.lr_scheduler must be 'none' or 'cosine'.")
        topk_mode = str(topk.get("mode", "max"))
        if topk_mode not in {"max", "min"}:
            raise ValueError("checkpoint.topk.mode must be 'max' or 'min'.")
        raw_betas = trainer.get("betas", [0.9, 0.999])
        if not isinstance(raw_betas, Sequence) or isinstance(raw_betas, (str, bytes)):
            raise ValueError("trainer.betas must be a sequence.")
        betas = tuple(config_float(value, name="trainer.betas") for value in raw_betas)
        if len(betas) != 2:
            raise ValueError("trainer.betas must contain exactly two values.")

        result = cls(
            trainer=TrainerOptions(
                execution=parse_execution_options(config),
                device=torch.device(str(trainer.get("device", "cpu"))),
                seed=config_int(trainer.get("seed", 42), name="trainer.seed"),
                deterministic=bool(trainer.get("deterministic", True)),
                epochs=config_int(trainer.get("epochs", 1)),
                batch_size=config_int(trainer.get("batch_size", 8)),
                max_train_steps=_optional_int(trainer.get("max_train_steps")),
                max_global_steps=_optional_int(trainer.get("max_global_steps")),
                max_val_batches=_optional_int(trainer.get("max_val_batches")),
                val_sample_batches=config_int(trainer.get("val_sample_batches", 1)),
                num_workers=config_int(trainer.get("num_workers", 0)),
                val_num_workers=config_int(trainer.get("val_num_workers", 0)),
                persistent_workers=bool(trainer.get("persistent_workers", True)),
                prefetch_factor=config_int(trainer.get("prefetch_factor", 2)),
                pin_memory=bool(trainer.get("pin_memory", False)),
                shuffle=bool(trainer.get("shuffle", True)),
                lr=config_float(trainer.get("lr", 1.0e-4)),
                betas=cast(tuple[float, float], betas),
                weight_decay=config_float(trainer.get("weight_decay", 1.0e-6)),
                eps=config_float(trainer.get("eps", 1.0e-8)),
                lr_scheduler=cast(Literal["none", "cosine"], scheduler),
                lr_warmup_steps=config_int(trainer.get("lr_warmup_steps", 0)),
                use_ema=bool(trainer.get("use_ema", False)),
                val_every=config_int(trainer.get("val_every", 1) or 0),
                sample_every=config_int(trainer.get("sample_every", 1) or 0),
                checkpoint_every=config_int(trainer.get("checkpoint_every", 0) or 0),
                tqdm=bool(trainer.get("tqdm", True)),
                console_metrics=bool(trainer.get("console_metrics", False)),
                resume_from=_optional_path(trainer.get("resume_from")),
            ),
            evaluation=EvaluationOptions(
                enabled=bool(evaluation.get("enabled", False)),
                rollout_every=config_int(evaluation.get("rollout_every", 0) or 0),
                monitor_key=str(evaluation.get("monitor_key", "eval/reward")),
                video_fps=config_int(evaluation_options.get("fps", 20)),
                diagnostics=parse_diagnostic_options(evaluation.get("diagnostics")),
                sampling_modes=parse_evaluation_sampling_modes(evaluation.get("sampling_modes")),
            ),
            checkpoint=CheckpointOptions(
                formats=_string_tuple(checkpoint.get("formats", ["pt"]), "checkpoint.formats"),
                topk_k=config_int(topk.get("k", 5)),
                topk_mode=cast(Literal["max", "min"], topk_mode),
            ),
            ema=EmaOptions(
                update_after_step=config_int(ema.get("update_after_step", 0)),
                inv_gamma=config_float(ema.get("inv_gamma", 1.0)),
                power=config_float(ema.get("power", 0.75)),
                min_value=config_float(ema.get("min_value", 0.0)),
                max_value=config_float(ema.get("max_value", ema.get("decay", 0.9999))),
            ),
            wandb=WandbOptions(
                enabled=bool(wandb_value if isinstance(wandb_value, bool) else wandb.get("enabled", False)),
                mode=str(wandb.get("mode", "offline")),
                project=str(wandb.get("project", "diffusion_policy_modified")),
                group=_optional_string(wandb.get("group")),
                run_id=_optional_string(wandb.get("id")),
                resume=_optional_string(wandb.get("resume")),
            ),
            logging_axis=logging_axis,
            diagnostic_publication=parse_publication_options(logging.get("diagnostics")),
        )
        result._validate()
        return result

    def _validate(self) -> None:
        """Validate positive limits and non-negative scheduling intervals."""

        trainer = self.trainer
        validate_seed(trainer.seed, name="trainer.seed")
        if trainer.epochs <= 0 or trainer.batch_size <= 0:
            raise ValueError("trainer.epochs and trainer.batch_size must be positive.")
        for name, value in (
            ("trainer.max_train_steps", trainer.max_train_steps),
            ("trainer.max_val_batches", trainer.max_val_batches),
            ("trainer.max_global_steps", trainer.max_global_steps),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive when configured.")
        intervals = {
            "trainer.val_every": trainer.val_every,
            "trainer.sample_every": trainer.sample_every,
            "trainer.checkpoint_every": trainer.checkpoint_every,
            "evaluation.rollout_every": self.evaluation.rollout_every,
        }
        for name, value in intervals.items():
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
        if trainer.val_sample_batches < 0:
            raise ValueError("trainer.val_sample_batches must be non-negative.")
        if self.checkpoint.topk_k < 0:
            raise ValueError("checkpoint.topk.k must be non-negative.")
        if self.evaluation.video_fps <= 0:
            raise ValueError("evaluation.options.fps must be positive.")
        if not self.checkpoint.formats:
            raise ValueError("checkpoint.formats must contain at least one format.")


def _section(config: Mapping[str, object], key: str) -> Mapping[str, object]:
    """Read one runtime config section and require mapping semantics."""

    return _as_mapping(config.get(key, {}), key)


def _as_mapping(value: object, name: str) -> Mapping[str, object]:
    """Validate and type-narrow an arbitrary config value to a mapping."""

    if not isinstance(value, Mapping):
        raise ValueError(f"Config section {name!r} must be a mapping.")
    return value


def _optional_int(value: object) -> int | None:
    """Parse a nullable integer option from YAML scalar values."""

    if value is None:
        return None
    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"expected an integer-compatible scalar, got {type(value).__name__}.")
    return int(value)


def _optional_path(value: object) -> Path | None:
    """Parse an empty/null path option as ``None`` or a ``Path``."""

    return None if value in (None, "") else Path(str(value))


def _optional_string(value: object) -> str | None:
    """Parse an empty/null scalar as ``None`` or a non-empty string."""

    return None if value in (None, "") else str(value)


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    """Parse a sequence of string-valued config entries."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence.")
    return tuple(str(item) for item in value)
