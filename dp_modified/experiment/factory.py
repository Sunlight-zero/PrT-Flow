"""Single composition root for training and standalone evaluation."""

from __future__ import annotations

from dp_modified.diagnostics.options import parse_diagnostic_options

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from dp_modified.core.horizon import Horizon
from dp_modified.core.config_values import config_int
from dp_modified.core.policy_artifacts import PolicyArtifactTemplate
from dp_modified.core.specs import ModelSpec
from dp_modified.experiment.bundle import ExperimentBundle
from dp_modified.experiment.component_factories import (
    build_backbone,
    build_encoder,
    build_process,
)
from dp_modified.experiment.component_options import (
    BackboneOptions,
    EncoderOptions,
    FlattenEncoderOptions,
    FlowMatchingConfig,
    OrthogonalCausalTransformerBackboneOptions,
    ProcessOptions,
    RateRationalQuadraticSplineScalarMapOptions,
    SACFlowBackboneOptions,
    parse_backbone_options,
    parse_encoder_options,
    parse_process_options,
)
from dp_modified.experiment.policy_config import PolicyBuildConfig, parse_policy_build_config
from dp_modified.processes.invertible_flow_matching import InvertibleFlowMatchingConfig
from dp_modified.processes.sac_flow_matching import SACFlowMatchingConfig
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy
from dp_modified.tasks.base import DatasetLimits, EvaluatorBuildContext, TaskDataBundle
from dp_modified.eval.base import EvaluationRunner
from dp_modified.tasks.registry import build_task
from dp_modified.data.normalizer import Normalizer
from dp_modified.training.seeding import seed_everything


def build_horizon(config: Mapping[str, object]) -> Horizon:
    """Build and validate the explicit future-action horizon contract."""

    horizon = _mapping(config, "horizon")
    alignment = horizon.get("action_alignment")
    if alignment != "future":
        raise ValueError(
            "horizon.action_alignment is required and must be 'future'; old "
            "observation-aligned checkpoint/config data cannot be safely interpreted."
        )
    return Horizon(
        obs_steps=config_int(horizon["obs_steps"], name="horizon.obs_steps"),
        pred_steps=config_int(horizon["pred_steps"], name="horizon.pred_steps"),
        action_steps=config_int(horizon["action_steps"], name="horizon.action_steps"),
        latency_steps=config_int(horizon["latency_steps"], name="horizon.latency_steps"),
        action_alignment="future",
    )


def build_experiment(
    config: Mapping[str, object],
    *,
    output_dir: Path,
    device: torch.device,
) -> ExperimentBundle:
    """Build one task/model/evaluator bundle from a resolved config mapping.

    Args:
        config: Fully resolved nested mapping. It contains ``horizon``,
            ``task.type/options``, ``model.encoder/backbone/process``, and
            trainer/evaluation sections; datasets return ``BatchDict`` samples
            with ``obs`` tensors ``(T_o,...)`` and actions ``(T_p,D_a)``.
        output_dir: Run directory used by task-owned evaluator artifacts.
        device: Device receiving the constructed policy modules.

    Returns:
        ``ExperimentBundle`` containing one policy, train/validation datasets,
        and an optional evaluator. The factory contains no task-specific
        training branch.
    """

    _validate_schema(config)
    trainer_config = _mapping(config, "trainer")
    seed_everything(
        config_int(trainer_config.get("seed", 42), name="trainer.seed"),
        deterministic=bool(trainer_config.get("deterministic", True)),
    )
    data = build_task_data(config)
    policy_config = parse_policy_build_config(config, required=True)
    if policy_config is None:
        raise AssertionError("required shared policy configuration unexpectedly parsed as None")
    policy = build_policy(
        policy_config,
        model_spec=data.model_spec,
        normalizer=data.normalizer,
        device=device,
    )
    artifact_template = _policy_artifact_template(config, data.model_spec)
    evaluator = build_task_evaluator(config, output_dir=output_dir, device=device,
                                     horizon=data.horizon, model_spec=data.model_spec)
    return ExperimentBundle(
        horizon=data.horizon,
        model_spec=data.model_spec,
        policy=policy,
        train_dataset=data.train_dataset,
        val_dataset=data.val_dataset,
        evaluator=evaluator,
        policy_artifact_template=artifact_template,
    )


def build_task_evaluator(
    config: Mapping[str, object], *, output_dir: Path, device: torch.device,
    horizon: Horizon, model_spec: ModelSpec,
) -> EvaluationRunner | None:
    """Build the task-owned evaluator with an independent artifact destination.

    Args: config: Resolved task/evaluation settings. output_dir: Owned output
        root. device: Policy device. horizon: Shared action/observation horizons.
        model_spec: Task-owned observation fields and action dimensions.
    Returns: An evaluator, or None when environment evaluation is disabled.
        Does not build a dataset, initialize a model, or reseed training.
    """
    evaluation = _mapping(config, "evaluation")
    if not bool(evaluation.get("enabled", False)):
        return None
    task_config = _mapping(config, "task")
    task = build_task(str(task_config["type"]), _mapping(task_config, "options"))
    return task.build_evaluator(
        context=EvaluatorBuildContext(output_dir=output_dir, device=device,
            horizon=horizon, model_spec=model_spec,
            diagnostics=parse_diagnostic_options(evaluation.get("diagnostics"))),
        options=_mapping(evaluation, "options"),
    )


def build_task_data(config: Mapping[str, object], *, require_asset_manifest: bool = False) -> TaskDataBundle:
    """Build task data resources without constructing a policy or evaluator.

    Args:
        config: Resolved configuration containing ``horizon``, ``task``, and
            trainer batch/limit settings. The task owns dataset semantics and
            returns validated ``BatchDict`` samples.
        require_asset_manifest: Hash the task-owned sources for provenance
            consumers; ordinary IL construction avoids extra full-data reads.

    Returns:
        A :class:`TaskDataBundle` containing the shared horizon, train/val
        datasets, current normalizer authority, and validated model spec.

    Raises:
        ValueError: If the common config schema or task data contract is
            invalid.
    """

    _validate_schema(config)
    horizon = build_horizon(config)
    trainer_config = _mapping(config, "trainer")
    task_config = _mapping(config, "task")
    task = build_task(str(task_config["type"]), _mapping(task_config, "options"))
    batch_size = config_int(trainer_config.get("batch_size", 1), name="trainer.batch_size")
    limits = DatasetLimits(
        max_train_samples=_max_samples(trainer_config.get("max_train_steps"), batch_size),
        # Validation scope is a runtime dataloader concern. Keep the task's
        # validation dataset intact and apply max_val_batches in Trainer/eval.
        max_val_samples=None,
    )
    bundle = task.build_data(horizon=horizon, limits=limits)
    if require_asset_manifest:
        from dp_modified.tasks.capabilities import DatasetAssetProvider

        if not isinstance(task, DatasetAssetProvider):
            raise ValueError("task does not provide dataset asset provenance.")
        bundle.asset_manifest = task.dataset_asset_manifest()
    return bundle


def build_policy(
    policy_config: PolicyBuildConfig,
    *,
    model_spec: ModelSpec,
    normalizer: Normalizer,
    device: torch.device,
) -> VisuomotorPolicy:
    """Build the canonical policy from typed policy config and task contract.

    Args:
        policy_config: Canonical future-action horizon and model component
            mappings parsed by :func:`parse_policy_build_config`.
        model_spec: Task-owned observation/action shape contract.
        normalizer: The normalizer shared by the policy and its task data.
        device: Destination device for every policy module.

    Returns:
        A fully constructed :class:`VisuomotorPolicy` on ``device``.

    Raises:
        ValueError: If component discriminators or their pairing are invalid.
    """

    components = _parse_and_validate_policy_sections(
        {
            "encoder": policy_config.encoder,
            "backbone": policy_config.backbone,
            "process": policy_config.process,
        },
        horizon=policy_config.horizon,
        model_spec=model_spec,
    )
    encoder, global_cond_dim = build_encoder(
        components.encoder,
        model_spec=model_spec,
        horizon=policy_config.horizon,
    )
    backbone = build_backbone(
        components.backbone,
        action_dim=model_spec.action_dim,
        global_cond_dim=global_cond_dim,
        horizon=policy_config.horizon,
    )
    return VisuomotorPolicy(
        encoder=encoder,
        backbone=backbone,
        process=build_process(components.process),
        normalizer=normalizer,
        horizon=policy_config.horizon,
        action_dim=model_spec.action_dim,
    ).to(device)


@dataclass(frozen=True)
class ParsedPolicyComponents:
    """Parsed student components whose pairing is valid for one model contract."""

    encoder: EncoderOptions
    backbone: BackboneOptions
    process: ProcessOptions


def parse_and_validate_policy_components(
    config: Mapping[str, object],
    *,
    horizon: Horizon,
    model_spec: ModelSpec | None = None,
) -> ParsedPolicyComponents:
    """Parse student encoder/backbone/process options and validate their pairing.

    Args:
        config: Resolved configuration containing ``model.encoder``,
            ``model.backbone``, and ``model.process`` mappings.
        horizon: Explicit future-action horizon used for component validation.
        model_spec: Optional task shape contract for encoder and action dimensions.

    Returns:
        Parsed typed component options. No module, cache directory, or teacher
        artifact is constructed by this preflight.

    Raises:
        ValueError: If any component discriminator/options or the component
            pairing is invalid for the current contract.
    """

    model_config = _mapping(config, "model")
    return _parse_and_validate_policy_sections(model_config, horizon=horizon, model_spec=model_spec)


def _parse_and_validate_policy_sections(
    model_config: Mapping[str, object],
    *,
    horizon: Horizon,
    model_spec: ModelSpec | None = None,
) -> ParsedPolicyComponents:
    """Parse one canonical model mapping and validate it before construction.

    Args:
        model_config: Mapping containing exactly the component sections used by
            the canonical policy builder.
        horizon: Future-action horizon used by encoder preflight.
        model_spec: Optional task observation and action shapes.

    Returns:
        Parsed component options with current-main pairing validation applied.
    """

    encoder_options = parse_encoder_options(_mapping(model_config, "encoder"))
    if model_spec is not None:
        _validate_encoder_preflight(encoder_options, model_spec=model_spec, horizon=horizon)
    backbone_options = parse_backbone_options(_mapping(model_config, "backbone"))
    process_options = parse_process_options(_mapping(model_config, "process"))
    if model_config.get("action_head") is not None:
        raise ValueError("model.action_head is unsupported in this release.")
    _validate_component_pairing(backbone_options, process_options, horizon=horizon)
    return ParsedPolicyComponents(
        encoder=encoder_options,
        backbone=backbone_options,
        process=process_options,
    )


def _validate_encoder_preflight(
    options: EncoderOptions,
    *,
    model_spec: ModelSpec,
    horizon: Horizon,
) -> None:
    """Validate encoder-only contract fields without constructing an encoder."""

    if horizon.obs_steps <= 0:
        raise ValueError("horizon.obs_steps must be positive for an encoder preflight.")
    if not model_spec.observation.fields:
        raise ValueError("ModelSpec must contain at least one observation field for an encoder preflight.")
    if isinstance(options, FlattenEncoderOptions) and options.keys is not None:
        unknown = set(options.keys) - set(model_spec.observation.fields)
        if unknown:
            raise ValueError(f"Encoder keys are absent from ModelSpec: {sorted(unknown)}")


def _validate_component_pairing(
    backbone_options: BackboneOptions,
    process_options: ProcessOptions,
    *,
    horizon: Horizon | None = None,
) -> None:
    """Reject unsupported typed backbone/process compositions before construction.

    Args:
        backbone_options: Parsed backbone configuration for one model.
        process_options: Parsed generative-process configuration for that
            model.

    Returns:
        ``None`` when the typed composition is supported.

    Raises:
        ValueError: If the process and backbone capabilities, finite-step
            range, or rate-RQS experiment constraints are incompatible.
    """

    backbone_type = _backbone_discriminator(backbone_options)
    process_type = _process_discriminator(process_options)
    if isinstance(process_options, InvertibleFlowMatchingConfig) and not isinstance(
        backbone_options, OrthogonalCausalTransformerBackboneOptions
    ):
        raise ValueError(
            "Invalid component pairing: "
            f"backbone.type={backbone_type}, process.type={process_type}; "
            "invertible_flow_matching requires a supported invertible local-map backbone."
        )
    if (
        isinstance(process_options, InvertibleFlowMatchingConfig)
        and isinstance(backbone_options, OrthogonalCausalTransformerBackboneOptions)
        and backbone_options.head_step_scale / float(process_options.num_inference_steps) > 1.0
    ):
        raise ValueError(
            "Invalid component pairing: "
            f"backbone.type={backbone_type}, head_step_scale={backbone_options.head_step_scale}, "
            f"process.type={process_type}, num_inference_steps={process_options.num_inference_steps}; "
            "finite homotopy fraction head_step_scale / num_inference_steps must be in [0,1]."
        )
    if (
        isinstance(process_options, InvertibleFlowMatchingConfig)
        and isinstance(backbone_options, OrthogonalCausalTransformerBackboneOptions)
        and isinstance(backbone_options.scalar_map, RateRationalQuadraticSplineScalarMapOptions)
    ):
        if process_options.training_mode != "finite_step":
            raise ValueError(
                "Invalid component pairing: backbone.scalar_map.type=rate_rqs, "
                f"process.type={process_type}, training_mode={process_options.training_mode}; "
                "rate_rqs requires training_mode=finite_step."
            )
        if backbone_options.head_step_scale != 1.0:
            raise ValueError(
                "Invalid component pairing: backbone.scalar_map.type=rate_rqs, "
                f"head_step_scale={backbone_options.head_step_scale}; rate_rqs requires head_step_scale=1.0."
            )
    if isinstance(backbone_options, OrthogonalCausalTransformerBackboneOptions) and not isinstance(
        process_options, (InvertibleFlowMatchingConfig, FlowMatchingConfig)
    ):
        raise ValueError(
            "Invalid component pairing: "
            f"backbone.type={backbone_type}, process.type={process_type}; "
            "Local-map backbones support only "
            "invertible_flow_matching or flow_matching."
        )


def _backbone_discriminator(options: BackboneOptions) -> str:
    """Return the public discriminator represented by typed backbone options."""

    if isinstance(options, SACFlowBackboneOptions):
        return options.actor_type
    if isinstance(options, OrthogonalCausalTransformerBackboneOptions):
        return "orthogonal_causal_transformer"
    return options.__class__.__name__.lower()


def _process_discriminator(options: ProcessOptions) -> str:
    """Return the public discriminator represented by typed process options."""

    if isinstance(options, InvertibleFlowMatchingConfig):
        return "invertible_flow_matching"
    if isinstance(options, FlowMatchingConfig):
        return "flow_matching"
    if isinstance(options, SACFlowMatchingConfig):
        return "sac_flow_matching"
    return options.__class__.__name__.removesuffix("Config").lower()


def _validate_schema(config: Mapping[str, object]) -> None:
    """Reject obsolete top-level sections in a resolved config mapping."""

    for obsolete in ("encoder", "backbone", "process", "rollout", "eval"):
        if obsolete in config:
            raise ValueError(
                f"Obsolete top-level config section {obsolete!r}; migrate components under "
                "'model' and environment settings under 'evaluation'."
            )
    task = _mapping(config, "task")
    if "name" in task or "type" not in task:
        raise ValueError("Config must use task.type as the only task selector.")
    trainer = _mapping(config, "trainer")
    if "rollout_every" in trainer:
        raise ValueError("trainer.rollout_every belongs under evaluation.rollout_every.")
    evaluation = _mapping(config, "evaluation")
    if "every_epochs" in evaluation:
        raise ValueError("evaluation.every_epochs was renamed to evaluation.rollout_every.")
    checkpoint = _mapping(config, "checkpoint")
    if "save_periodic_full_state" in checkpoint:
        raise ValueError("last checkpoints always contain full training state; remove save_periodic_full_state.")
    if "save_topk_full_state" in checkpoint:
        raise ValueError("Top-k checkpoints are model-only; remove checkpoint.save_topk_full_state.")
    if "save_last_full_state" in checkpoint:
        raise ValueError("last checkpoints always contain full training state; remove checkpoint.save_last_full_state.")
    if "max_val_steps" in trainer:
        raise ValueError(
            "trainer.max_val_steps was ambiguously named; use trainer.max_val_batches for validation dataset batches."
        )


def _mapping(config: Mapping[str, object], key: str) -> dict[str, object]:
    """Return one named config subsection as a mutable string-key mapping."""

    value = config.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Config section {key!r} must be a mapping.")
    return dict(value)


def _max_samples(max_steps: object, batch_size: int) -> int | None:
    """Convert an optional per-epoch batch limit into a sample limit."""

    if max_steps is None:
        return None
    if not isinstance(max_steps, (int, float, str)):
        raise ValueError("trainer max step limits must be numeric.")
    return max(1, int(max_steps) * batch_size)


def _policy_artifact_template(
    config: Mapping[str, object],
    model_spec: ModelSpec,
) -> PolicyArtifactTemplate | None:
    """Return a portable template for the supported SAC-Flow IL composition.

    Args:
        config: Resolved IL configuration.
        model_spec: Task model contract used to guard the supported state/action
            dimensions before a checkpoint advertises portability.

    Returns:
        A neutral SAC-Flow artifact template, or ``None`` for non-portable
        encoders/processes/backbones.
    """

    model = _mapping(config, "model")
    encoder = _mapping(model, "encoder")
    backbone = _mapping(model, "backbone")
    process = _mapping(model, "process")
    if (
        str(encoder.get("type", "flatten")) not in {"flatten", "fake"}
        or str(backbone.get("type", "")) not in {"flow_g", "flow_t"}
        or str(process.get("type", "")) != "sac_flow_matching"
    ):
        return None
    if model_spec.action_dim != 5 or len(model_spec.observation.fields) != 1:
        return None
    observation_key, observation = next(iter(model_spec.observation.fields.items()))
    if observation_key != "state" or tuple(observation.shape) != (46,):
        return None
    raw_keys = encoder.get("keys", [observation_key])
    if not isinstance(raw_keys, Sequence) or isinstance(raw_keys, (str, bytes)):
        return None
    keys = tuple(str(key) for key in raw_keys)
    if keys != ("state",):
        return None
    return PolicyArtifactTemplate(
        schema_version=2,
        codec="sac_flow_actor",
        config_key="config",
        default_state="ema" if bool(_mapping(config, "trainer").get("use_ema", False)) else "online",
        state_paths={"online": "policy_state", "ema": "ema_policy_state"},
    )
