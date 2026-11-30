"""Standalone RL training entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from dp_modified.core.config import apply_overrides, load_yaml_config, save_yaml_config
from dp_modified.core.config_comparison import require_declared_differences
from dp_modified.core.run_naming import resolve_run_dir
from dp_modified.core.run_resume import ResumeSource, resolve_resume_source
from dp_modified.diagnostics.options import validate_checkpoint_probes_disabled
from dp_modified.experiment.rl_factory import build_rl_experiment, validate_rl_config
from dp_modified.rl.runtime.trainer import RLTrainer
from dp_modified.rl.runtime.rng import seed_everything
from dp_modified.training.execution import configure_execution, parse_execution_options
from dp_modified.training.loggers import load_wandb_run_id


def _configure_wandb_resume(config: dict[str, object], source: ResumeSource) -> None:
    """Reuse the prior RL W&B identity when logging remains enabled.

    Args:
        config: Mutable resolved RL configuration receiving flattened W&B
            identity fields under ``logging``.
        source: Resolved source run whose identity is loaded.

    Returns:
        ``None`` after updating the raw configuration in place.
    """

    logging = config.setdefault("logging", {})
    if not isinstance(logging, dict):
        raise ValueError("Config section 'logging' must be a mapping.")
    if not bool(logging.get("wandb", False)):
        return
    run_id = load_wandb_run_id(source.run_dir)
    if run_id is None:
        configured_id = logging.get("wandb_id")
        if configured_id in (None, ""):
            raise ValueError(
                f"Cannot automatically resume W&B: no prior run id was found in {source.run_dir}. "
                "Set logging.wandb_id explicitly or disable W&B for this resume."
            )
        run_id = str(configured_id)
    logging["wandb_id"] = run_id
    logging["wandb_resume"] = "allow"


def main() -> None:
    """Resolve a finite RL run, apply its arithmetic setting, and train.

    Returns:
        ``None`` after the configured public training lifecycle. Explicit
        trainer execution settings are applied before model construction;
        omitted settings preserve the current Torch environment.
    """

    parser = argparse.ArgumentParser(description="Train a dp_modified RL workflow.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Run directory or full-state checkpoint to resume; defaults output to the original run directory.",
    )
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--baseline-config", type=Path, help="Compare against this resolved baseline before building the run.")
    parser.add_argument("--allow-difference", action="append", default=[], help="One exact dotted config path intentionally changed from the baseline.")
    parser.add_argument("--check-config-only", action="store_true", help="Validate config options and exit before opening datasets, simulators or outputs.")
    args = parser.parse_args()
    if args.allow_difference and args.baseline_config is None:
        parser.error("--allow-difference requires --baseline-config")
    resume_source = resolve_resume_source(args.resume_from) if args.resume_from is not None else None
    config_path = args.config if args.config is not None else None if resume_source is None else resume_source.config_path
    if config_path is None:
        parser.error("--config is required unless --resume-from identifies an existing run")
    config = apply_overrides(load_yaml_config(config_path), args.overrides)
    validate_checkpoint_probes_disabled(config)
    if config.get("warm_start") is not None:
        parser.error("warm_start is unsupported in this release.")
    execution_options = parse_execution_options(config)
    if args.baseline_config is not None:
        differences = require_declared_differences(
            load_yaml_config(args.baseline_config), config, args.allow_difference
        )
        for key, (left, right) in differences.items():
            print(f"Declared config difference {key}: {left!r} -> {right!r}", flush=True)
    if args.check_config_only:
        options = validate_rl_config(config)
        print(f"Configuration valid: {options.algorithm_type}, {options.environment.type}, "
              f"{options.collector.budget.amount} primitive steps.", flush=True)
        return
    seed = int(config.get("seed", 0))
    configure_execution(execution_options)
    seed_everything(seed)
    if resume_source is not None:
        config["resume_from"] = str(resume_source.checkpoint_path)
        _configure_wandb_resume(config, resume_source)
    output_dir = args.output_dir
    if output_dir is None and resume_source is not None:
        output_dir = resume_source.run_dir
    run_dir = resolve_run_dir(
        output_root=Path(config.get("output_root", "runs")),
        config_name=str(config.get("name", "reference_sac")),
        explicit_output_dir=output_dir,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    config["name"] = run_dir.name
    config["output_root"] = str(run_dir.parent)
    save_yaml_config(config, run_dir / "config.yaml")
    bundle = None
    trainer = None
    try:
        bundle = build_rl_experiment(
            config,
            run_dir=run_dir,
            resume_from=None if resume_source is None else resume_source.checkpoint_path,
        )
        print(
            f"[config] run_dir={run_dir} algorithm={bundle.options.algorithm_type} "
            f"device={bundle.options.device} total_frames={bundle.options.collector.budget.amount}",
            flush=True,
        )
        if bool(config.get("dry_run", False)):
            print(f"Prepared RL run directory: {run_dir}")
            return
        trainer = RLTrainer(
            config,
            collector=bundle.collector,
            algorithm=bundle.algorithm,
            evaluator=bundle.evaluator,
            run_dir=run_dir,
        )
        trainer.fit()
    finally:
        # ``fit`` and the trainer constructor are themselves leak-safe; the
        # CLI repeats the idempotent close so a constructor/resume/W&B failure
        # is covered by the same build→init→fit transaction.
        if trainer is not None:
            trainer.close()
        elif bundle is not None:
            bundle.close()
    print(f"Finished RL run: {run_dir}")


if __name__ == "__main__":
    main()
