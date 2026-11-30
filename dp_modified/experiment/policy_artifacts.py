"""Registry and SAC-Flow codec for portable canonical-policy artifacts."""

from __future__ import annotations

from dp_modified.diagnostics.types import DiagnosticOptions

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast

import torch

from dp_modified.core.checkpoint_types import (
    IL_MODEL_SCHEMA_VERSION,
    IL_SCHEMA_VERSION,
    RL_SCHEMA_VERSION,
    PolicyTransferState,
    parse_policy_transfer_state,
)
from dp_modified.core.config_values import config_int
from dp_modified.core.horizon import Horizon
from dp_modified.core.policy_artifacts import (
    PolicyArtifactDescriptor,
    canonical_config_sha256,
    descriptor_from_mapping,
    resolve_dotted_mapping,
)
from dp_modified.core.specs import ModelSpec
from dp_modified.data.normalizer import Normalizer
from dp_modified.eval.base import EvaluationRunner
from dp_modified.experiment.policy_config import (
    PolicyBuildConfig,
    parse_policy_build_config,
    policy_config_mapping,
    policy_config_sha256,
)
from dp_modified.experiment.factory import build_policy
from dp_modified.policy.transfer import load_policy_transfer_state
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy
from dp_modified.rl.algorithms.sac_flow.policy import parse_sac_flow_policy_state
from dp_modified.tasks.base import EvaluatorBuildContext
from dp_modified.tasks.capabilities import EvaluationModelSpecProvider, PolicyNormalizerProvider
from dp_modified.experiment.evaluation_execution import EvaluationExecution, evaluation_policy_config
from dp_modified.tasks.registry import build_task
from dp_modified.tasks.robomimic_lowdim import relocate_evaluation_hdf5


@dataclass(frozen=True)
class SACFlowEvaluationBuildSpec:
    """Immutable SAC-Flow evaluation description using complete policy state.

    Args:
        task_type: Registered task discriminator for a task-backed policy.
        environment_name: Task-owned environment identifier.
        observation_key: Single low-dimensional task observation key.
        policy_config: Canonical horizon, encoder, backbone, and process
            mapping shared by IL and SAC-Flow RL.
        policy_transfer_state: Complete canonical policy module plus ordinary
            normalizer state selected by the artifact descriptor.
        source_workflow: Whether the artifact came from IL or RL.
        source_state_key: Dotted checkpoint path selected by the descriptor.
        task_options: Task-owned construction options, including dataset paths
            only when the evaluator itself needs them.
    """

    task_type: Literal["ogbench_lowdim", "robomimic_lowdim"]
    environment_name: str
    observation_key: str
    policy_config: PolicyBuildConfig
    policy_transfer_state: PolicyTransferState
    source_workflow: Literal["il", "rl"]
    source_state_key: str
    task_options: Mapping[str, object]

    @property
    def horizon(self) -> Horizon:
        """Return the canonical future-action horizon."""

        return self.policy_config.horizon


@dataclass(frozen=True)
class PortableEvaluationOptions:
    """Runtime-only options allowed to override a portable artifact."""

    device: str
    max_steps: int
    episodes: int
    n_vis: int
    start_seed: int
    fps: int
    policy_seed: int
    sampling_protocol: Literal["fixed_panel", "source_stream"] | None = None
    stop_on_success: bool | None = None

    def as_mapping(self) -> dict[str, object]:
        """Return task-neutral evaluator options."""

        result: dict[str, object] = {
            "max_steps": self.max_steps,
            "episodes": self.episodes,
            "n_vis": self.n_vis,
            "start_seed": self.start_seed,
            "fps": self.fps,
            "policy_seed": self.policy_seed,
        }
        if self.sampling_protocol is not None:
            result["sampling_protocol"] = self.sampling_protocol
        if self.stop_on_success is not None:
            result["stop_on_success"] = self.stop_on_success
        return result


@dataclass(frozen=True)
class PortableEvaluationComponents:
    """Codec output consumed by the shared standalone evaluation builder."""

    spec: SACFlowEvaluationBuildSpec
    options: PortableEvaluationOptions
    descriptor: PolicyArtifactDescriptor


@dataclass(frozen=True)
class PortableEvaluationRuntime:
    """Constructed canonical policy and task-owned evaluator."""

    policy: VisuomotorPolicy
    evaluator: EvaluationRunner
    model_spec: ModelSpec


class PolicyArtifactCodec(Protocol):
    """Decode one registered descriptor into neutral evaluation components."""

    def decode(
        self,
        payload: Mapping[str, object],
        *,
        runtime_overrides: Sequence[str],
    ) -> PortableEvaluationComponents:
        """Validate a checkpoint and return its portable evaluation spec."""

        ...


class SACFlowActorCodec:
    """Decode schema-2 complete-policy SAC-Flow artifacts."""

    def decode(
        self,
        payload: Mapping[str, object],
        *,
        runtime_overrides: Sequence[str],
    ) -> PortableEvaluationComponents:
        """Validate descriptor, config, transfer state, and runtime options."""

        return _decode_actor_artifact(
            payload,
            runtime_overrides=runtime_overrides,
            expected_key=(2, "sac_flow_actor"),
        )


def _decode_actor_artifact(
    payload: Mapping[str, object],
    *,
    runtime_overrides: Sequence[str],
    expected_key: tuple[int, str],
) -> PortableEvaluationComponents:
        """Decode shared descriptor/config/state fields then validate topology."""

        descriptor = descriptor_from_mapping(payload.get("policy_artifact"))
        if (descriptor.schema_version, descriptor.codec) != expected_key:
            raise ValueError(
                "unsupported policy artifact registry key: "
                f"({descriptor.schema_version!r}, {descriptor.codec!r}); expected {expected_key!r}."
            )
        workflow = payload.get("workflow")
        if workflow not in {"il", "rl"}:
            raise ValueError("SAC-Flow artifact workflow must be 'il' or 'rl'.")
        source_workflow = cast(Literal["il", "rl"], workflow)
        _validate_outer_schema(payload, source_workflow, expected_algorithm="sac_flow")
        if payload.get("checkpoint_kind") not in {"model", "full_state"}:
            raise ValueError("portable SAC-Flow artifact checkpoint_kind must be 'model' or 'full_state'.")
        expected_config_key = "config" if source_workflow == "il" else "resolved_config"
        if descriptor.config_key != expected_config_key:
            raise ValueError(
                f"SAC-Flow {source_workflow} artifact must use config_key={expected_config_key!r}."
            )
        config_value = payload.get(expected_config_key)
        if not isinstance(config_value, Mapping):
            raise ValueError(f"SAC-Flow artifact is missing mapping {expected_config_key!r}.")
        config = dict(config_value)
        if canonical_config_sha256(config) != descriptor.config_sha256:
            raise ValueError("SAC-Flow artifact config_sha256 does not match checkpoint config.")
        expected_paths = (
            {"online": "policy_state", "ema": "ema_policy_state"}
            if source_workflow == "il"
            else {"online": "policy_state.policy"}
        )
        _validate_state_paths(descriptor, expected_paths, source_workflow)
        state_path = descriptor.state_paths.get(descriptor.default_state)
        if state_path is None:
            raise ValueError("SAC-Flow artifact default_state has no declared state path.")
        if source_workflow == "rl":
            wrapper_path = state_path.removesuffix(".policy")
            if wrapper_path == state_path:
                raise ValueError("SAC-Flow RL state path must point to policy_state.policy.")
            wrapper = resolve_dotted_mapping(payload, wrapper_path)
            transfer = parse_sac_flow_policy_state(wrapper, field_name=wrapper_path)["policy"]
        else:
            transfer = parse_policy_transfer_state(
                resolve_dotted_mapping(payload, state_path),
                field_name=state_path,
            )
        policy_config = parse_policy_build_config(config, required=True)
        if policy_config is None:
            raise AssertionError("required portable policy configuration unexpectedly parsed as None")
        if str(policy_config.process.get("type", "")) == "invertible_flow_matching":
            algorithm = _mapping(config, "algorithm")
            algorithm_options = _mapping(algorithm, "options")
            if source_workflow != "rl" or algorithm_options.get("policy_density") != "exact_action":
                raise ValueError("exact SAC-Flow artifact requires an explicit RL exact_action density contract.")
        task_type, task_options = _task_from_config(config, source_workflow)
        observation_key = str(task_options.get("observation_key", "state"))
        environment_name = str(task_options.get("environment_name", ""))
        _validate_policy_scope(
            policy_config,
            task_type=task_type,
            environment_name=environment_name,
            observation_key=observation_key,
        )
        if transfer["policy_config_sha256"] != policy_config_sha256(policy_config):
            raise ValueError(
                f"SAC-Flow artifact {state_path!r} policy_config_sha256 does not match config model/horizon."
            )
        options = _portable_options(config, runtime_overrides, workflow=source_workflow)
        return PortableEvaluationComponents(
            spec=SACFlowEvaluationBuildSpec(
                task_type=cast(
                    Literal["ogbench_lowdim", "robomimic_lowdim"],
                    task_type,
                ),
                environment_name=environment_name,
                observation_key=observation_key,
                policy_config=policy_config,
                policy_transfer_state=transfer,
                source_workflow=source_workflow,
                source_state_key=state_path,
                task_options=task_options,
            ),
            options=options,
            descriptor=descriptor,
        )


POLICY_ARTIFACT_REGISTRY: dict[tuple[int, str], PolicyArtifactCodec] = {
    (2, "sac_flow_actor"): SACFlowActorCodec(),
}


def decode_policy_artifact(
    payload: Mapping[str, object],
    *,
    runtime_overrides: Sequence[str] = (),
) -> PortableEvaluationComponents:
    """Dispatch a checkpoint only by its registered ``(schema, codec)`` key."""

    descriptor = descriptor_from_mapping(payload.get("policy_artifact"))
    codec = POLICY_ARTIFACT_REGISTRY.get((descriptor.schema_version, descriptor.codec))
    if codec is None:
        raise ValueError(
            "unregistered policy artifact schema/codec: "
            f"({descriptor.schema_version!r}, {descriptor.codec!r})."
        )
    return codec.decode(payload, runtime_overrides=runtime_overrides)


def build_portable_evaluation_runtime(
    components: PortableEvaluationComponents,
    *,
    output_dir: Path,
    device: torch.device,
    diagnostic_options: DiagnosticOptions = DiagnosticOptions(),
    execution: EvaluationExecution = "saved",
    robomimic_hdf5: Path | None = None,
) -> PortableEvaluationRuntime:
    """Build one canonical policy and task evaluator from codec output.

    Args:
        components: Codec-validated immutable policy/task spec and runtime
            evaluation options.
        output_dir: Run directory receiving task-owned rollout artifacts.
        device: Device selected by the portable runtime override whitelist.
        diagnostic_options: Optional evaluator diagnostics; independent of the
            saved policy's mathematical and execution configuration.
        execution: Saved execution, or an eager construction copy disabling
            compilation/CUDA graphs while strict loading uses the saved identity.
        robomimic_hdf5: Local file matching the archived HDF5 digest.

    Returns:
        The common ``VisuomotorPolicy`` plus task-owned evaluator.

    Raises:
        ValueError: If task normalizer construction or strict policy transfer
            loading fails.
        TypeError: If the task does not expose the required evaluator or
            normalizer capabilities.
    """

    spec = components.spec
    runtime_config = evaluation_policy_config(spec.policy_config, execution=execution)
    task_options = spec.task_options
    if robomimic_hdf5 is not None:
        task_options = relocate_evaluation_hdf5(spec.task_type, task_options, robomimic_hdf5)
    task = build_task(spec.task_type, task_options)
    model_spec = (task.build_evaluation_model_spec()
                  if isinstance(task, EvaluationModelSpecProvider) else task.model_spec)
    if not isinstance(task, PolicyNormalizerProvider):
        raise TypeError(f"portable task {spec.task_type!r} does not provide build_policy_normalizer.")
    normalizer = task.build_policy_normalizer(model_spec=model_spec)
    if not isinstance(normalizer, Normalizer):
        raise TypeError("portable task policy normalizer must be a Normalizer.")
    policy = build_policy(
        runtime_config,
        model_spec=model_spec,
        normalizer=normalizer,
        device=device,
    )
    load_policy_transfer_state(
        policy,
        spec.policy_config,
        spec.policy_transfer_state,
        strict=True,
    )
    build_evaluator = getattr(task, "build_evaluator", None)
    if not callable(build_evaluator):
        raise TypeError(f"portable task {spec.task_type!r} does not provide build_evaluator.")
    evaluator = build_evaluator(
        context=EvaluatorBuildContext(
            output_dir=output_dir,
            device=device,
            horizon=spec.horizon,
            model_spec=model_spec,
            diagnostics=diagnostic_options,
        ),
        options=components.options.as_mapping(),
    )
    if evaluator is None or not isinstance(evaluator, EvaluationRunner):
        raise TypeError("portable task evaluator must implement EvaluationRunner.")
    return PortableEvaluationRuntime(policy=policy, evaluator=evaluator, model_spec=model_spec)


def runtime_override_options(
    config: Mapping[str, object],
    overrides: Sequence[str],
    *,
    workflow: Literal["il", "rl"],
) -> PortableEvaluationOptions:
    """Parse portable runtime overrides for an explicitly verified workflow."""

    return _portable_options(config, overrides, workflow=workflow)


def spec_signature(spec: SACFlowEvaluationBuildSpec) -> dict[str, object]:
    """Return immutable policy/task identity used for compatibility checks."""

    return _signature_from_parts(
        task_type=spec.task_type,
        environment_name=spec.environment_name,
        observation_key=spec.observation_key,
        policy_config=spec.policy_config,
        task_options=spec.task_options,
    )


def config_signature(
    config: Mapping[str, object],
    *,
    workflow: Literal["il", "rl"],
) -> dict[str, object]:
    """Return the canonical policy/task identity declared by a run config.

    Args:
        config: Resolved IL or RL run configuration saved beside a checkpoint.
        workflow: Checkpoint workflow selecting the task-owned config section.

    Returns:
        The same immutable identity shape returned by :func:`spec_signature`.

    Raises:
        ValueError: If the config does not describe the supported portable
            SAC-Flow task/policy scope or lacks a canonical policy section.
    """

    policy_config = parse_policy_build_config(config, required=True)
    if policy_config is None:
        raise AssertionError("required portable policy configuration unexpectedly parsed as None")
    task_type, task_options = _task_from_config(config, workflow)
    observation_key = str(task_options.get("observation_key", "state"))
    environment_name = str(task_options.get("environment_name", ""))
    _validate_policy_scope(
        policy_config,
        task_type=task_type,
        environment_name=environment_name,
        observation_key=observation_key,
    )
    return _signature_from_parts(
        task_type=task_type,
        environment_name=environment_name,
        observation_key=observation_key,
        policy_config=policy_config,
        task_options=task_options,
    )


def _signature_from_parts(
    *,
    task_type: str,
    environment_name: str,
    observation_key: str,
    policy_config: PolicyBuildConfig,
    task_options: Mapping[str, object],
) -> dict[str, object]:
    """Build one stable policy/task identity mapping from parsed components."""

    signature: dict[str, object] = {
        "task_type": task_type,
        "environment_name": environment_name,
        "observation_key": observation_key,
        "policy_config_sha256": policy_config_sha256(policy_config),
        "policy_config": policy_config_mapping(policy_config),
        "task_options": dict(task_options),
    }
    return signature


def _validate_outer_schema(
    payload: Mapping[str, object],
    workflow: Literal["il", "rl"],
    *,
    expected_algorithm: str = "sac_flow",
) -> None:
    """Validate outer checkpoint schema without interpreting policy state."""

    if workflow == "rl":
        if payload.get("schema_version") != RL_SCHEMA_VERSION:
            raise ValueError(f"SAC-Flow RL portable artifact requires current outer RL schema_version={RL_SCHEMA_VERSION}; use the one-shot converter for older artifacts.")
        if payload.get("algorithm") != expected_algorithm:
            raise ValueError(
                f"portable RL artifact requires algorithm={expected_algorithm!r}."
            )
        return
    schema = payload.get("schema_version")
    if schema not in {IL_MODEL_SCHEMA_VERSION, IL_SCHEMA_VERSION}:
        raise ValueError(
            "SAC-Flow IL portable artifact requires outer IL schema_version in "
            f"{{{IL_MODEL_SCHEMA_VERSION}, {IL_SCHEMA_VERSION}}}."
        )


def _validate_state_paths(
    descriptor: PolicyArtifactDescriptor,
    expected_paths: Mapping[str, str],
    workflow: Literal["il", "rl"],
) -> None:
    """Validate descriptor state labels against the complete-state schema."""

    for state_name, path in descriptor.state_paths.items():
        expected_path = expected_paths.get(state_name)
        if path != expected_path:
            raise ValueError(
                f"SAC-Flow {workflow} artifact state {state_name!r} must use "
                f"path {expected_path!r}, got {path!r}."
            )
    if descriptor.default_state not in descriptor.state_paths:
        raise ValueError("SAC-Flow artifact default_state has no declared state path.")


def _task_from_config(
    config: Mapping[str, object],
    workflow: Literal["il", "rl"],
) -> tuple[str, dict[str, object]]:
    """Extract the task-owned section without branching on model topology."""

    if workflow == "il":
        task_section = _mapping(config, "task")
    else:
        environment = _mapping(config, "environment")
        environment_options = _mapping(environment, "options")
        task_section = _mapping(environment_options, "task")
    task_type = str(task_section.get("type", ""))
    return task_type, _mapping(task_section, "options")


def _validate_policy_scope(
    policy_config: PolicyBuildConfig,
    *,
    task_type: str,
    environment_name: str,
    observation_key: str,
) -> None:
    """Validate task-backed lowdim SAC-Flow portable evaluation scope."""


    if task_type not in {"ogbench_lowdim", "robomimic_lowdim"}:
        raise ValueError(
            "SAC-Flow artifact supports task-backed OGBench or Robomimic lowdim policies, "
            f"got {task_type!r}."
        )
    if task_type == "ogbench_lowdim" and not environment_name:
        raise ValueError("SAC-Flow artifact config is missing environment_name.")
    if observation_key != "state":
        raise ValueError("portable lowdim SAC-Flow evaluation requires observation_key='state'.")
    horizon = policy_config.horizon
    if horizon.latency_steps != 0:
        raise ValueError("portable lowdim SAC-Flow evaluation requires latency_steps=0.")
    encoder = policy_config.encoder
    encoder_type = str(encoder.get("type", "flatten"))
    if encoder_type not in {"flatten", "fake"}:
        raise ValueError("portable SAC-Flow evaluation requires the flatten encoder.")
    keys = _string_tuple(encoder.get("keys", [observation_key]), "model.encoder.keys")
    if keys != (observation_key,):
        raise ValueError("portable SAC-Flow evaluation supports exactly one selected observation key.")
    exact_action = str(policy_config.process.get("type", "")) == "invertible_flow_matching"
    if exact_action and horizon.pred_steps != horizon.action_steps:
        raise ValueError("SAC-Flow exact action artifact requires Tp == Ta.")
    if not exact_action and str(policy_config.backbone.get("type", "")) not in {"flow_g", "flow_t"}:
        raise ValueError("SAC-Flow artifact backbone must be flow_g or flow_t.")
    if not exact_action and str(policy_config.process.get("type", "")) != "sac_flow_matching":
        raise ValueError("SAC-Flow artifact requires model.process.type='sac_flow_matching'.")
    process_steps = config_int(policy_config.process.get("num_inference_steps", 0))
    if process_steps <= 0:
        raise ValueError("portable SAC-Flow num_inference_steps must be positive.")


def _portable_options(
    config: Mapping[str, object],
    overrides: Sequence[str],
    *,
    workflow: Literal["il", "rl"],
) -> PortableEvaluationOptions:
    """Parse workflow-owned runtime options while keeping policy immutable."""

    if workflow == "il":
        trainer = _mapping(config, "trainer")
        device = str(trainer.get("device", "cpu"))
        evaluation = _mapping(config, "evaluation")
        values = dict(_mapping(evaluation, "options"))
        values.setdefault("episodes", 50)
    else:
        collector = _mapping(config, "collector")
        device = str(collector.get("device", "cpu"))
        values = dict(_mapping(config, "evaluation"))
        values.setdefault("episodes", 1)
    if "n_episodes" in values:
        raise ValueError("portable evaluation requires current episodes; migrate historical config once.")
    for raw in overrides:
        if "=" not in raw:
            raise ValueError(f"Override must use key=value format, got {raw!r}.")
        key, raw_value = raw.split("=", 1)
        key = key.strip()
        value: object = _parse_scalar(raw_value.strip())
        expected_device_key = "trainer.device" if workflow == "il" else "collector.device"
        if key == expected_device_key:
            device = str(value)
            continue
        if workflow == "il" and key.startswith("evaluation.options."):
            field = key.removeprefix("evaluation.options.")
        elif workflow == "rl" and key.startswith("evaluation."):
            field = key.removeprefix("evaluation.")
        else:
            raise ValueError(f"portable evaluation override is not allowed: {key!r}.")
        if field not in {"max_steps", "episodes", "n_vis", "fps", "start_seed", "policy_seed", "sampling_protocol", "stop_on_success"}:
            raise ValueError(f"portable evaluation override is not allowed: {key!r}.")
        values[field] = value
    start_seed = config_int(values.get("start_seed", 0))
    raw_policy_seed = values.get("policy_seed")
    policy_seed = start_seed if raw_policy_seed is None else config_int(raw_policy_seed)
    raw_sampling_protocol = values.get("sampling_protocol")
    if raw_sampling_protocol not in (None, "fixed_panel", "source_stream"):
        raise ValueError("sampling_protocol must be fixed_panel or source_stream.")
    sampling_protocol: Literal["fixed_panel", "source_stream"] | None = None
    if raw_sampling_protocol is not None:
        sampling_protocol = "source_stream" if raw_sampling_protocol == "source_stream" else "fixed_panel"
    stop_on_success = values.get("stop_on_success")
    if stop_on_success is not None and not isinstance(stop_on_success, bool):
        raise ValueError("evaluation.stop_on_success must be a boolean.")
    result = PortableEvaluationOptions(
        device=device,
        max_steps=config_int(values.get("max_steps", 1000)),
        episodes=config_int(values.get("episodes", 50)),
        n_vis=config_int(values.get("n_vis", 0)),
        start_seed=start_seed,
        fps=config_int(values.get("fps", 20)),
        policy_seed=policy_seed,
        sampling_protocol=sampling_protocol,
        stop_on_success=stop_on_success,
    )
    if result.max_steps <= 0 or result.episodes <= 0 or result.fps <= 0:
        raise ValueError("portable evaluation max_steps, episodes, and fps must be positive.")
    if result.n_vis < 0 or result.n_vis > result.episodes:
        raise ValueError("portable evaluation n_vis must be between zero and episodes.")
    if result.start_seed < 0 or result.policy_seed < 0:
        raise ValueError("portable evaluation start_seed and policy_seed must be non-negative.")
    return result


def _mapping(parent: Mapping[str, object], key: str) -> dict[str, object]:
    """Read one nested config mapping with a contextual error."""

    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"portable SAC-Flow config section {key!r} must be a mapping.")
    return dict(value)


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    """Parse a sequence of string-valued portable config entries."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence.")
    return tuple(str(item) for item in value)


def _parse_scalar(value: str) -> object:
    """Parse one CLI scalar using the repository YAML dependency."""

    import yaml

    return yaml.safe_load(value)


__all__ = [
    "POLICY_ARTIFACT_REGISTRY",
    "PortableEvaluationComponents",
    "PortableEvaluationOptions",
    "PortableEvaluationRuntime",
    "SACFlowActorCodec",
    "SACFlowEvaluationBuildSpec",
    "build_portable_evaluation_runtime",
    "decode_policy_artifact",
    "config_signature",
    "runtime_override_options",
    "spec_signature",
]
