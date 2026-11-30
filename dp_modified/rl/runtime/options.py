"""Algorithm-neutral RL run options and one-shot schema parser."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal, Mapping, cast

from dp_modified.core.file_integrity import parse_sha256
from dp_modified.training.logging_types import LoggingAxis, parse_logging_axis
from dp_modified.training.execution import RuntimeExecutionOptions, parse_execution_options
from dp_modified.rl.runtime.policy_initialization import PolicyInitializationOptions
from dp_modified.rl.contracts.budget import BudgetUnit, CollectionBudget
from dp_modified.diagnostics.options import PublicationOptions, parse_diagnostic_options, parse_publication_options
from dp_modified.diagnostics.types import DiagnosticOptions


@dataclass(frozen=True)
class EnvironmentOptions:
    """Environment provider settings shared by all RL algorithms."""

    type: Literal["gym", "toy", "task"]
    environment_id: str | None = None
    task_type: str | None = None
    task_options: Mapping[str, object] | None = None
    state_dim: int = 2
    max_steps: int = 32


@dataclass(frozen=True)
class CollectorOptions:
    """Backend, device, and finite collection scope."""

    backend: str
    frames_per_batch: int
    budget: CollectionBudget
    init_random_frames: int
    device: str
    storing_device: str
    start_method: str


@dataclass(frozen=True)
class EvaluationOptions:
    """Cadence/monitor/scope plus protocol settings validated by their task owner."""

    protocol: str
    episodes: int
    max_steps: int | None
    every_steps: int
    start_step: int
    monitor_key: str
    start_seed: int
    n_vis: int
    fps: int
    policy_seed: int
    protocol_options: Mapping[str, object]
    diagnostics: DiagnosticOptions = DiagnosticOptions()
    evaluate_at_start: bool = False
    evaluate_at_end: bool = True


@dataclass(frozen=True)
class TopKOptions:
    """Model artifact retention policy."""

    k: int
    mode: Literal["max", "min"]


@dataclass(frozen=True)
class ModelCheckpointCoordinate:
    """Exact committed algorithm stage/step at which to retain an actor artifact."""

    stage: str
    step: int


@dataclass(frozen=True)
class CheckpointOptions:
    """Checkpoint cadence and artifact policy."""

    every_steps: int
    periodic_keep: int | None
    save_replay: bool
    initial_model_name: str | None
    topk: TopKOptions
    model_at: tuple[ModelCheckpointCoordinate, ...] = ()


@dataclass(frozen=True)
class RLRunOptions:
    """Fully resolved shared RL options plus opaque algorithm options."""

    seed: int
    environment: EnvironmentOptions
    collector: CollectorOptions
    evaluation: EvaluationOptions
    checkpoint: CheckpointOptions
    logging_every_steps: int
    logging_step_every_updates: int
    logging_axis: LoggingAxis
    algorithm_type: str
    algorithm_options: Mapping[str, object]
    policy_init: PolicyInitializationOptions | None = None
    execution: RuntimeExecutionOptions = RuntimeExecutionOptions()
    diagnostic_publication: PublicationOptions = PublicationOptions()

    @property
    def device(self) -> str:
        """Return the collector/algorithm device selected by the run.

        Returns:
            Explicit Torch device string from collector options.
        """

        return self.collector.device


def _validate_keys(mapping: Mapping[str, object], allowed: set[str], section: str) -> None:
    """Reject unknown keys in a fixed config section.

    Args:
        mapping: Deserialized fixed-schema section.
        allowed: Finite set owned by that section's parser.
        section: Human-readable configuration location.
    Returns:
        None after vocabulary validation.
    """
    unknown = set(mapping) - allowed
    if unknown:
        raise ValueError(f"unsupported {section} options: {sorted(unknown)}.")


def _mapping(parent: Mapping[str, object], key: str) -> Mapping[str, object]:
    """Return a required mapping and reject a silently malformed section."""

    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"RL config section {key!r} must be a mapping.")
    return value


def _model_checkpoint_coordinates(value: object) -> tuple[ModelCheckpointCoordinate, ...]:
    """Validate configured exact stage checkpoints without interpreting stages.

    Args:
        value: YAML list of mappings containing exactly ``stage`` (a safe
            lowercase algorithm-owned label) and ``step`` (positive integer
            committed stage coordinate). Duplicate coordinates are rejected.

    Returns:
        Ordered immutable coordinates for model-only artifacts. The shared
        trainer matches exact coordinates and does not add evaluation events.
    """

    if not isinstance(value, list):
        raise ValueError("checkpoint.model_at must be a list of stage/step mappings.")
    coordinates: list[ModelCheckpointCoordinate] = []
    for entry in value:
        if not isinstance(entry, Mapping) or set(entry) != {"stage", "step"}:
            raise ValueError("checkpoint.model_at entries must contain exactly stage and step.")
        stage, step = entry["stage"], entry["step"]
        if not isinstance(stage, str) or re.fullmatch(r"[a-z][a-z0-9_-]*", stage) is None:
            raise ValueError("checkpoint.model_at stage must be a safe lowercase stage label.")
        if not isinstance(step, int) or isinstance(step, bool) or step <= 0:
            raise ValueError("checkpoint.model_at step must be a positive integer.")
        coordinate = ModelCheckpointCoordinate(stage=stage, step=step)
        if coordinate in coordinates:
            raise ValueError("checkpoint.model_at contains a duplicate stage/step coordinate.")
        coordinates.append(coordinate)
    return tuple(coordinates)


def _reject_legacy_cadence(section: Mapping[str, object], *, section_name: str) -> None:
    """Reject the removed frame-based cadence key instead of ignoring it.

    Args:
        section: One resolved RL configuration section.
        section_name: Human-readable section name used in the error.

    Raises:
        ValueError: If the removed ``every_frames`` key is present.
    """

    if "every_frames" in section:
        raise ValueError(
            f"{section_name}.every_frames was removed; use {section_name}.every_steps in RL schema 2."
        )
    if section.get("cadence_unit", "logical_commit") != "logical_commit":
        raise ValueError(f"{section_name}.cadence_unit must preserve 'logical_commit'.")


def _evaluation_flag(options: Mapping[str, object], key: str, *, default: bool) -> bool:
    """Validate a shared evaluation lifecycle switch.

    Args:
        options: Raw evaluation mapping containing cadence and rollout scope.
        key: Lifecycle option name to read.
        default: Boolean used when the option is omitted.

    Returns:
        The configured boolean, rejecting strings and numeric substitutes.
    """

    value = options.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"evaluation.{key} must be a boolean.")
    return value


def parse_rl_options(config: Mapping[str, object], *, run_dir: Path) -> RLRunOptions:
    """Parse the migrated algorithm-neutral RL YAML schema.

    Args:
        config: Mapping with ``environment``, ``collector``, ``algorithm``,
            ``evaluation``, and ``checkpoint`` sections.
        run_dir: Run directory reserved for builder-owned artifact defaults.

    Returns:
        Validated shared options.  Algorithm-specific values remain opaque in
        ``algorithm_options`` and are not interpreted by the runtime Trainer.
    """

    del run_dir
    environment = _mapping(config, "environment")
    _validate_keys(environment, {"type", "options"}, "environment")
    environment_type = str(environment.get("type", ""))
    if environment_type not in {"gym", "toy", "task"}:
        raise ValueError("environment.type must be 'gym', 'toy', or 'task'.")
    env_options = _mapping(environment, "options")
    if environment_type in {"gym", "toy"}:
        _validate_keys(env_options, {"id", "state_dim", "max_steps"}, "environment.options")
    if environment_type == "gym":
        environment_id = str(env_options.get("id", ""))
        if not environment_id:
            raise ValueError("environment.options.id must be non-empty for environment.type='gym'.")
        env = EnvironmentOptions(type="gym", environment_id=environment_id)
    elif environment_type == "toy":
        env = EnvironmentOptions(
            type="toy",
            state_dim=_integer(env_options.get("state_dim", 2)),
            max_steps=_integer(env_options.get("max_steps", 32)),
        )
    else:
        _validate_keys(env_options, {"task", "id", "state_dim", "max_steps"}, "environment.options")
        task = _mapping(env_options, "task")
        _validate_keys(task, {"type", "options"}, "environment.options.task")
        task_type = str(task.get("type", ""))
        if not task_type:
            raise ValueError("environment.options.task.type must be non-empty for environment.type='task'.")
        task_options = task.get("options", {})
        if not isinstance(task_options, Mapping):
            raise ValueError("environment.options.task.options must be a mapping.")
        env = EnvironmentOptions(type="task", task_type=task_type, task_options=dict(task_options))
    collector_mapping = _mapping(config, "collector")
    if "total_frames" in collector_mapping:
        raise ValueError("collector.total_frames was replaced; run the one-shot RL foundation config migration.")
    _validate_keys(collector_mapping, {"backend", "frames_per_batch", "budget", "init_random_frames", "device", "storing_device", "start_method"}, "collector")
    budget_mapping = _mapping(collector_mapping, "budget")
    if set(budget_mapping) != {"amount", "unit"}:
        raise ValueError("collector.budget requires exactly amount and unit.")
    unit = budget_mapping["unit"]
    if not isinstance(unit, str) or unit not in {"primitive_steps", "decisions", "nominal_primitive_steps"}:
        raise ValueError("unsupported collector.budget.unit.")
    amount = budget_mapping["amount"]
    if not isinstance(amount, int) or isinstance(amount, bool):
        raise ValueError("collector.budget.amount must be an integer.")
    collector = CollectorOptions(
        backend=str(collector_mapping.get("backend", "torchrl_sync")),
        frames_per_batch=_integer(collector_mapping["frames_per_batch"]),
        budget=CollectionBudget(_integer(budget_mapping["amount"]), cast(BudgetUnit, unit)),
        init_random_frames=_integer(collector_mapping.get("init_random_frames", 0)),
        device=str(collector_mapping.get("device", "cpu")),
        storing_device=str(collector_mapping.get("storing_device", "cpu")),
        start_method=str(collector_mapping.get("start_method", "spawn")),
    )
    algorithm = _mapping(config, "algorithm")
    _validate_keys(algorithm, {"type", "options"}, "algorithm")
    algorithm_type = str(algorithm.get("type", ""))
    if not algorithm_type:
        raise ValueError("algorithm.type must be a non-empty registry selector.")
    algorithm_options_value = algorithm.get("options", {})
    if not isinstance(algorithm_options_value, Mapping):
        raise ValueError("algorithm.options must be a mapping.")
    evaluation_mapping = _mapping(config, "evaluation")
    _reject_legacy_cadence(evaluation_mapping, section_name="evaluation")
    protocol = str(evaluation_mapping.get("protocol", "episodes"))
    if not protocol:
        raise ValueError("evaluation.protocol must be nonempty; its task owner validates supported values.")
    start_seed = _integer(evaluation_mapping.get("start_seed", 0))
    raw_policy_seed = evaluation_mapping.get("policy_seed")
    policy_seed = start_seed if raw_policy_seed is None else _integer(raw_policy_seed)
    evaluation = EvaluationOptions(
        protocol=protocol,
        episodes=_integer(evaluation_mapping.get("episodes", 1)),
        max_steps=(None if evaluation_mapping.get("max_steps") is None
                   else _integer(evaluation_mapping["max_steps"])),
        every_steps=_integer(evaluation_mapping.get("every_steps", 0)),
        start_step=_nonnegative_integer(
            evaluation_mapping.get("start_step", 0),
            name="evaluation.start_step",
        ),
        monitor_key=str(evaluation_mapping.get("monitor_key", "eval/reward")),
        start_seed=start_seed,
        n_vis=_integer(evaluation_mapping.get("n_vis", 0)),
        fps=_integer(evaluation_mapping.get("fps", 20)),
        policy_seed=policy_seed,
        evaluate_at_start=_evaluation_flag(evaluation_mapping, "evaluate_at_start", default=False),
        evaluate_at_end=_evaluation_flag(evaluation_mapping, "evaluate_at_end", default=True),
        protocol_options={key: value for key, value in evaluation_mapping.items()
                          if key not in {"protocol", "episodes", "max_steps", "every_steps", "start_step", "monitor_key",
                                         "start_seed", "n_vis", "fps", "policy_seed", "cadence_unit", "diagnostics",
                                         "evaluate_at_start", "evaluate_at_end"}},
        diagnostics=parse_diagnostic_options(evaluation_mapping.get("diagnostics")),
    )
    checkpoint_mapping = _mapping(config, "checkpoint")
    _validate_keys(checkpoint_mapping, {"every_steps", "cadence_unit", "periodic_keep", "save_replay", "initial_model_name", "topk", "formats", "model_at"}, "checkpoint")
    if checkpoint_mapping.get("formats", ["pt"]) != ["pt"]:
        raise ValueError("RL checkpoint.formats supports only ['pt'].")
    _reject_legacy_cadence(checkpoint_mapping, section_name="checkpoint")
    topk_mapping = checkpoint_mapping.get("topk", {})
    if not isinstance(topk_mapping, Mapping):
        raise ValueError("checkpoint.topk must be a mapping.")
    _validate_keys(topk_mapping, {"k", "mode"}, "checkpoint.topk")
    mode = str(topk_mapping.get("mode", "max"))
    if mode not in {"max", "min"}:
        raise ValueError("checkpoint.topk.mode must be 'max' or 'min'.")
    checkpoint = CheckpointOptions(
        every_steps=_integer(checkpoint_mapping.get("every_steps", 0)),
        periodic_keep=_optional_positive_integer(
            checkpoint_mapping.get("periodic_keep"),
            name="checkpoint.periodic_keep",
        ),
        save_replay=bool(checkpoint_mapping.get("save_replay", True)),
        initial_model_name=_optional_checkpoint_name(checkpoint_mapping.get("initial_model_name")),
        topk=TopKOptions(k=_integer(topk_mapping.get("k", 0)), mode=cast(Literal["max", "min"], mode)),
        model_at=_model_checkpoint_coordinates(checkpoint_mapping.get("model_at", [])),
    )
    policy_init = _parse_policy_init(config.get("policy_init"))
    logging_mapping = config.get("logging", {})
    if not isinstance(logging_mapping, Mapping):
        raise ValueError("RL config section 'logging' must be a mapping when present.")
    _validate_keys(logging_mapping, {"every_steps", "cadence_unit", "step_every_updates", "x_axis", "wandb", "wandb_mode",
        "wandb_project", "wandb_entity", "wandb_group", "wandb_tags", "wandb_id", "wandb_resume", "diagnostics"}, "logging")
    _reject_legacy_cadence(logging_mapping, section_name="logging")
    logging_every_steps = _integer(logging_mapping.get("every_steps", 0))
    logging_step_every_updates = _integer(logging_mapping.get("step_every_updates", 1))
    logging_axis = parse_logging_axis(logging_mapping.get("x_axis", "lifecycle_step"))
    if not collector.backend:
        raise ValueError("collector.backend must be a non-empty string.")
    if collector.frames_per_batch <= 0 or collector.budget.amount <= 0:
        raise ValueError("collector frame budgets must be positive.")
    if collector.init_random_frames < 0 or collector.init_random_frames > collector.budget.amount:
        raise ValueError("collector.init_random_frames must be within total_frames.")
    if evaluation.episodes <= 0 or (evaluation.max_steps is not None and evaluation.max_steps <= 0):
        raise ValueError("evaluation episodes and max_steps must be positive.")
    if (
        evaluation.n_vis < 0
        or evaluation.n_vis > evaluation.episodes
        or evaluation.fps <= 0
    ):
        raise ValueError("evaluation n_vis must be within episodes, fps positive, and n_envs positive.")
    if evaluation.start_seed < 0 or evaluation.policy_seed < 0:
        raise ValueError("evaluation start_seed and policy_seed must be non-negative.")
    if (
        evaluation.every_steps < 0
        or evaluation.start_step < 0
        or checkpoint.every_steps < 0
        or logging_every_steps < 0
        or checkpoint.topk.k < 0
    ):
        raise ValueError("cadence and top-k values must be non-negative.")
    if logging_step_every_updates <= 0:
        raise ValueError("logging.step_every_updates must be positive.")
    return RLRunOptions(
        seed=_integer(config.get("seed", 0)),
        environment=env,
        collector=collector,
        evaluation=evaluation,
        checkpoint=checkpoint,
        logging_every_steps=logging_every_steps,
        logging_step_every_updates=logging_step_every_updates,
        logging_axis=logging_axis,
        algorithm_type=algorithm_type,
        algorithm_options=dict(algorithm_options_value),
        policy_init=policy_init,
        execution=parse_execution_options(config),
        diagnostic_publication=parse_publication_options(logging_mapping.get("diagnostics")),
    )


def _optional_positive_integer(value: object, *, name: str) -> int | None:
    """Parse an optional positive integer retention count.

    Args:
        value: YAML scalar or ``None`` for the legacy unbounded policy.
        name: Fully qualified option name used in validation errors.

    Returns:
        A positive integer, or ``None`` when retention is unspecified.

    Raises:
        ValueError: If the value is bool, non-integral, or non-positive.
    """

    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer or null.")
    return value


def _integer(value: object) -> int:
    """Parse an integer-compatible YAML scalar without introducing ``Any``."""

    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"expected an integer-compatible scalar, got {type(value).__name__}.")
    return int(value)


def _nonnegative_integer(value: object, *, name: str) -> int:
    """Parse a strict non-negative integer option.

    Args:
        value: Candidate configuration scalar.
        name: Fully qualified option name used in validation errors.

    Returns:
        The validated integer value.

    Raises:
        ValueError: If ``value`` is not an integer or is negative.
    """

    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


def _optional_checkpoint_name(value: object) -> str | None:
    """Parse a single filename for a stable actor-only checkpoint.

    Args:
        value: Optional YAML scalar below ``checkpoint.initial_model_name``.

    Returns:
        A ``.pt`` filename, or ``None`` when stable initial saving is disabled.

    Raises:
        ValueError: If the value is not a plain filename ending in ``.pt``.
    """

    if value is None:
        return None
    if not isinstance(value, str) or not value or Path(value).name != value or not value.endswith(".pt"):
        raise ValueError("checkpoint.initial_model_name must be a plain non-empty .pt filename or null.")
    return value


def _parse_policy_init(value: object) -> PolicyInitializationOptions | None:
    """Parse the optional top-level IL-to-RL actor initialization section."""

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("RL config section 'policy_init' must be a mapping when present.")
    _validate_keys(value, {"checkpoint", "checkpoint_sha256", "state", "strict", "report_path"}, "policy_init")
    checkpoint = value.get("checkpoint")
    if not isinstance(checkpoint, (str, Path)) or not str(checkpoint):
        raise ValueError("policy_init.checkpoint must be a non-empty path.")
    state = str(value.get("state", "ema"))
    if state not in {"online", "ema"}:
        raise ValueError("policy_init.state must be 'online' or 'ema'.")
    report_value = value.get("report_path")
    if report_value is not None and not isinstance(report_value, (str, Path)):
        raise ValueError("policy_init.report_path must be a path when present.")
    raw_checkpoint_sha256 = value.get("checkpoint_sha256")
    checkpoint_sha256 = (
        None
        if raw_checkpoint_sha256 is None
        else parse_sha256(raw_checkpoint_sha256, name="policy_init.checkpoint_sha256")
    )
    raw_strict = value.get("strict", True)
    if not isinstance(raw_strict, bool):
        raise ValueError("policy_init.strict must be a boolean.")
    return PolicyInitializationOptions(
        checkpoint=Path(checkpoint),
        checkpoint_sha256=checkpoint_sha256,
        state=cast(Literal["online", "ema"], state),
        strict=raw_strict,
        report_path=None if report_value is None else Path(report_value),
    )
