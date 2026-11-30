"""Named checkpoint schemas and runtime parsers shared by IL and RL."""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import PurePosixPath, PureWindowsPath
import re
from typing import Literal, NotRequired, TypedDict, cast

import numpy as np
import torch

from dp_modified.core.numpy_types import NumpyUInt32Array
from dp_modified.data.normalizer import NormalizerState, parse_normalizer_state
from dp_modified.envs.semantics import EnvironmentSemanticsPayload, parse_environment_semantics


IL_MODEL_SCHEMA_VERSION = 2
IL_SCHEMA_VERSION = 3
RL_SCHEMA_VERSION = 3

StateMapping = Mapping[str, object]
PythonRandomState = tuple[int, tuple[int, ...], float | None]
NumpyRandomState = tuple[str, NumpyUInt32Array, int, int, float]


class PolicyTransferState(TypedDict):
    """Complete canonical policy plus ordinary-normalizer transfer state."""

    schema_version: Literal[1]
    module_state: Mapping[str, torch.Tensor]
    normalizer_state: NormalizerState
    policy_config_sha256: str


class _ILCheckpointCommon(TypedDict):
    """Fields shared by model-only and resumable IL checkpoints."""

    schema_version: int
    workflow: Literal["il"]
    config: Mapping[str, object]
    epoch: int
    global_step: int
    policy_state: PolicyTransferState
    ema_policy_state: PolicyTransferState | None
    ema_optimization_step: int | None
    topk_state: list[tuple[float, str]]
    policy_artifact: NotRequired[Mapping[str, object]]


class ILModelCheckpoint(_ILCheckpointCommon):
    """Actor state and reproduction metadata used for IL evaluation."""

    checkpoint_kind: Literal["model"]


class ILFullCheckpoint(_ILCheckpointCommon):
    """Resumable IL checkpoint including optimizer, scheduler, and RNG state."""

    checkpoint_kind: Literal["full_state"]
    optimizer_state: StateMapping
    scheduler_state: StateMapping | None
    epoch_step: int
    training_generator_state: torch.Tensor
    training_crop_generator_state: torch.Tensor
    random_state: PythonRandomState
    numpy_random_state: NumpyRandomState
    torch_random_state: torch.Tensor
    cuda_random_state: list[torch.Tensor] | None


class RLProgressPayload(TypedDict):
    """Serialized committed RL lifecycle counters."""

    run_steps: int
    env_steps: int
    update_steps: int
    collected_batches: int
    stage: str
    stage_steps: int
    learner_updates: int
    decision_transitions: int
    collection_rounds: int


class RLRuntimeStatePayload(TypedDict):
    """Serialized shared RL cadence and progress state."""

    progress: RLProgressPayload
    last_evaluated_progress: int | None
    next_evaluation_run_steps: int | None
    next_checkpoint_run_steps: int | None
    next_logging_run_steps: int | None


class RLDataPipelineArtifactPayload(TypedDict):
    """One strict, run-relative, byte-exact pipeline artifact descriptor."""

    path: str
    copy_mode: Literal["byte_exact"]
    sha256: str


class RLLegacyCoordinates(TypedDict):
    """Producer coordinates retained without reinterpreting historical counts."""

    run_steps: int
    env_steps: int
    update_steps: int
    collected_batches: NotRequired[int]
    stage: NotRequired[str]
    stage_steps: NotRequired[int]
    learner_updates: NotRequired[int]
    decision_transitions: NotRequired[int]
    collection_rounds: NotRequired[int]


class RLCountOriginPayload(TypedDict):
    """Explicit native or post-migration origin of current typed event counts."""

    kind: Literal["native", "post_migration"]
    legacy_coordinates: RLLegacyCoordinates | None
    source_checkpoint_sha256: str | None


class RLCollectionBoundaryPayload(TypedDict):
    """Accounting dropped at the preserved new-environment resume boundary."""

    pending_rows: int
    statistics_resume_semantics: Literal["new_generation_drop_unfinished_accounting"]


class RLDataPipelinePayload(TypedDict):
    """Small replay state plus strict run-relative artifact descriptors."""

    schema_version: Literal[2]
    state: StateMapping
    artifacts: Mapping[str, RLDataPipelineArtifactPayload]


class RLGlobalRNGStatePayload(TypedDict):
    """Complete process-global RNG state stored by every RL full checkpoint."""

    python: PythonRandomState
    numpy: NumpyRandomState
    torch: torch.Tensor
    cuda: list[torch.Tensor] | None


class _RLCheckpointCommon(TypedDict):
    """Fields shared by RL model-only and resumable checkpoints."""

    schema_version: int
    workflow: Literal["rl"]
    algorithm: str
    policy_state: StateMapping
    resolved_config: Mapping[str, object]
    environment_semantics: EnvironmentSemanticsPayload
    environment_semantics_sha256: str
    count_origin: RLCountOriginPayload
    policy_artifact: NotRequired[Mapping[str, object]]


class RLModelCheckpoint(_RLCheckpointCommon):
    """Actor-only RL checkpoint used by standalone task evaluation."""

    checkpoint_kind: Literal["model"]
    monitor_key: str
    monitor_value: float
    run_steps: int
    env_steps: int
    update_steps: int


class RLFullCheckpoint(_RLCheckpointCommon):
    """Resumable RL checkpoint with algorithm, collector, replay, and RNG state."""

    checkpoint_kind: Literal["full_state"]
    algorithm_state: StateMapping
    runtime_state: RLRuntimeStatePayload
    collector_state: StateMapping
    data_pipeline_state: RLDataPipelinePayload | None
    rng_states: RLGlobalRNGStatePayload
    topk_state: list[tuple[float, str]]
    resume_semantics: Literal["new_episode_boundary"]
    collection_boundary_state: RLCollectionBoundaryPayload


ILCheckpointPayload = ILModelCheckpoint | ILFullCheckpoint
RLCheckpointPayload = RLModelCheckpoint | RLFullCheckpoint
CheckpointPayload = ILCheckpointPayload | RLCheckpointPayload


def parse_checkpoint_payload(value: object) -> CheckpointPayload:
    """Parse one deserialized mapping into a validated checkpoint variant.

    Args:
        value: Raw object returned by a third-party deserializer such as
            ``torch.load``.

    Returns:
        A validated IL/RL model/full-state payload whose required fields and
        shared nested structures match its discriminator pair. State mappings
        retain their concrete mapping objects so PyTorch ``state_dict``
        metadata is not discarded.

    Raises:
        ValueError: If a discriminator, required field, or shared nested
            structure is absent or has an incompatible runtime type.
    """

    payload = _mapping(value, "checkpoint")
    workflow = _string(payload, "workflow")
    kind = _string(payload, "checkpoint_kind")
    if workflow == "il" and kind == "model":
        return _parse_il_model(payload)
    if workflow == "il" and kind == "full_state":
        return _parse_il_full(payload)
    if workflow == "rl" and kind == "model":
        return _parse_rl_model(payload)
    if workflow == "rl" and kind == "full_state":
        return _parse_rl_full(payload)
    raise ValueError(f"unsupported checkpoint discriminator workflow={workflow!r}, checkpoint_kind={kind!r}.")


def _parse_il_model(payload: Mapping[object, object]) -> ILModelCheckpoint:
    """Parse an IL actor-only checkpoint after discriminator selection."""

    schema_version = _integer(payload, "schema_version")
    if schema_version != IL_MODEL_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported IL model checkpoint schema {schema_version}; expected {IL_MODEL_SCHEMA_VERSION}."
        )
    result = ILModelCheckpoint(
        schema_version=schema_version,
        workflow="il",
        checkpoint_kind="model",
        config=_string_mapping_field(payload, "config"),
        epoch=_integer(payload, "epoch"),
        global_step=_integer(payload, "global_step"),
        policy_state=_parse_policy_transfer_field(payload, "policy_state"),
        ema_policy_state=_optional_policy_transfer_field(payload, "ema_policy_state"),
        ema_optimization_step=_optional_integer(payload, "ema_optimization_step"),
        topk_state=_topk_state(payload, "topk_state"),
    )
    _copy_policy_artifact(payload, result)
    return result


def _parse_il_full(payload: Mapping[object, object]) -> ILFullCheckpoint:
    """Parse a resumable IL checkpoint and its optimizer/RNG fields."""

    schema_version = _integer(payload, "schema_version")
    if schema_version != IL_SCHEMA_VERSION:
        raise ValueError(
            "unsupported IL full-state checkpoint schema; run "
            f"convert_il_policy_checkpoint.py to create schema_version={IL_SCHEMA_VERSION}, "
            f"got {schema_version}."
        )

    result = ILFullCheckpoint(
        schema_version=schema_version,
        workflow="il",
        checkpoint_kind="full_state",
        config=_string_mapping_field(payload, "config"),
        epoch=_integer(payload, "epoch"),
        global_step=_integer(payload, "global_step"),
        policy_state=_parse_policy_transfer_field(payload, "policy_state"),
        ema_policy_state=_optional_policy_transfer_field(payload, "ema_policy_state"),
        ema_optimization_step=_optional_integer(payload, "ema_optimization_step"),
        topk_state=_topk_state(payload, "topk_state"),
        optimizer_state=_string_mapping_field(payload, "optimizer_state"),
        scheduler_state=_optional_string_mapping(payload, "scheduler_state"),
        epoch_step=_integer(payload, "epoch_step"),
        training_generator_state=_tensor(payload, "training_generator_state"),
        training_crop_generator_state=_tensor(payload, "training_crop_generator_state"),
        random_state=_python_random_state(payload, "random_state"),
        numpy_random_state=_numpy_random_state(payload, "numpy_random_state"),
        torch_random_state=_tensor(payload, "torch_random_state"),
        cuda_random_state=_optional_tensor_list(payload, "cuda_random_state"),
    )
    _copy_policy_artifact(payload, result)
    return result


def _parse_rl_model(payload: Mapping[object, object]) -> RLModelCheckpoint:
    """Parse an RL actor-only checkpoint and monitor coordinates."""

    result = RLModelCheckpoint(
        schema_version=_schema_version(payload, RL_SCHEMA_VERSION, "RL"),
        workflow="rl",
        checkpoint_kind="model",
        algorithm=_nonempty_string(payload, "algorithm"),
        policy_state=_string_mapping_field(payload, "policy_state"),
        resolved_config=_string_mapping_field(payload, "resolved_config"),
        monitor_key=_nonempty_string(payload, "monitor_key"),
        monitor_value=_floating(payload, "monitor_value"),
        run_steps=_integer(payload, "run_steps"),
        env_steps=_integer(payload, "env_steps"),
        update_steps=_integer(payload, "update_steps"),
        environment_semantics=parse_environment_semantics(payload.get("environment_semantics")).mapping(),
        environment_semantics_sha256=_sha256(payload, "environment_semantics_sha256"),
        count_origin=_count_origin(payload),
    )
    _copy_policy_artifact(payload, result)
    return result


def _parse_rl_full(payload: Mapping[object, object]) -> RLFullCheckpoint:
    """Parse a resumable RL checkpoint and its shared runtime structures."""

    schema_version = _schema_version(payload, RL_SCHEMA_VERSION, "RL")
    resume_semantics = _string(payload, "resume_semantics")
    if resume_semantics != "new_episode_boundary":
        raise ValueError(
            "checkpoint.resume_semantics must be 'new_episode_boundary', "
            f"got {resume_semantics!r}."
        )
    result = RLFullCheckpoint(
        schema_version=schema_version,
        workflow="rl",
        checkpoint_kind="full_state",
        algorithm=_nonempty_string(payload, "algorithm"),
        policy_state=_string_mapping_field(payload, "policy_state"),
        resolved_config=_string_mapping_field(payload, "resolved_config"),
        algorithm_state=_string_mapping_field(payload, "algorithm_state"),
        runtime_state=_rl_runtime_state(payload, "runtime_state"),
        collector_state=_string_mapping_field(payload, "collector_state"),
        data_pipeline_state=_optional_data_pipeline(payload, "data_pipeline_state"),
        rng_states=cast(
            RLGlobalRNGStatePayload,
            _string_mapping_field(payload, "rng_states"),
        ),
        topk_state=_topk_state(payload, "topk_state"),
        resume_semantics="new_episode_boundary",
        environment_semantics=parse_environment_semantics(payload.get("environment_semantics")).mapping(),
        environment_semantics_sha256=_sha256(payload, "environment_semantics_sha256"),
        count_origin=_count_origin(payload),
        collection_boundary_state=_collection_boundary(payload),
    )
    _copy_policy_artifact(payload, result)
    return result


def _collection_boundary(payload: Mapping[object, object]) -> RLCollectionBoundaryPayload:
    """Parse finite observed accounting at a new-episode resume boundary.

    Args:
        payload: Raw public checkpoint envelope.
    Returns:
        Pending observed row count, never interpreted as consumed progress.
    """
    boundary = _mapping_field(payload, "collection_boundary_state")
    if set(boundary) != {"pending_rows", "statistics_resume_semantics"} or boundary.get("statistics_resume_semantics") != "new_generation_drop_unfinished_accounting":
        raise ValueError("unsupported checkpoint collection boundary fields/semantics.")
    rows = _integer(boundary, "pending_rows")
    if rows < 0:
        raise ValueError("pending collection rows must be nonnegative.")
    return RLCollectionBoundaryPayload(pending_rows=rows, statistics_resume_semantics="new_generation_drop_unfinished_accounting")


def _count_origin(payload: Mapping[object, object]) -> RLCountOriginPayload:
    """Validate explicit provenance of native or post-migration event counters.

    Args:
        payload: Raw public checkpoint envelope.
    Returns:
        Fixed origin with historical coordinates retained without multiplication.
    """
    origin = _mapping_field(payload, "count_origin")
    if set(origin) != {"kind", "legacy_coordinates", "source_checkpoint_sha256"}:
        raise ValueError("checkpoint count_origin fields must be exact.")
    if origin.get("kind") == "native":
        if origin.get("legacy_coordinates") is not None or origin.get("source_checkpoint_sha256") is not None:
            raise ValueError("native count origin must not claim migration evidence.")
        return RLCountOriginPayload(kind="native", legacy_coordinates=None, source_checkpoint_sha256=None)
    if origin.get("kind") != "post_migration":
        raise ValueError("checkpoint count_origin.kind is unsupported.")
    legacy = _mapping_field(origin, "legacy_coordinates")
    if set(legacy) - set(RLLegacyCoordinates.__annotations__):
        raise ValueError("legacy coordinate fields are unsupported.")
    coordinates = RLLegacyCoordinates(run_steps=_integer(legacy, "run_steps"),
                                      env_steps=_integer(legacy, "env_steps"), update_steps=_integer(legacy, "update_steps"))
    for name, value in legacy.items():
        if name != "stage" and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise ValueError("legacy coordinates must be nonnegative integers.")
    if "collected_batches" in legacy:
        coordinates["collected_batches"] = _integer(legacy, "collected_batches")
    if "stage_steps" in legacy:
        coordinates["stage_steps"] = _integer(legacy, "stage_steps")
    if "learner_updates" in legacy:
        coordinates["learner_updates"] = _integer(legacy, "learner_updates")
    if "decision_transitions" in legacy:
        coordinates["decision_transitions"] = _integer(legacy, "decision_transitions")
    if "collection_rounds" in legacy:
        coordinates["collection_rounds"] = _integer(legacy, "collection_rounds")
    if "stage" in legacy:
        coordinates["stage"] = _nonempty_string(legacy, "stage")
    return RLCountOriginPayload(kind="post_migration", legacy_coordinates=coordinates,
                               source_checkpoint_sha256=_sha256(origin, "source_checkpoint_sha256"))


def _rl_runtime_state(payload: Mapping[object, object], key: str) -> RLRuntimeStatePayload:
    """Parse shared RL cadence state and its nested progress mapping."""

    runtime = _mapping_field(payload, key)
    progress = _mapping_field(runtime, "progress", prefix=f"checkpoint.{key}")
    result = RLRuntimeStatePayload(
        progress=RLProgressPayload(
            run_steps=_integer(progress, "run_steps", prefix=f"checkpoint.{key}.progress"),
            env_steps=_integer(progress, "env_steps", prefix=f"checkpoint.{key}.progress"),
            update_steps=_integer(progress, "update_steps", prefix=f"checkpoint.{key}.progress"),
            collected_batches=_integer(progress, "collected_batches", prefix=f"checkpoint.{key}.progress"),
            stage=_string(progress, "stage", prefix=f"checkpoint.{key}.progress"),
            stage_steps=_integer(progress, "stage_steps", prefix=f"checkpoint.{key}.progress"),
            learner_updates=_integer(progress, "learner_updates", prefix=f"checkpoint.{key}.progress"),
            decision_transitions=_integer(progress, "decision_transitions", prefix=f"checkpoint.{key}.progress"),
            collection_rounds=_integer(progress, "collection_rounds", prefix=f"checkpoint.{key}.progress"),
        ),
        last_evaluated_progress=_optional_integer(
            runtime, "last_evaluated_progress", prefix=f"checkpoint.{key}"
        ),
        next_evaluation_run_steps=_optional_integer(
            runtime, "next_evaluation_run_steps", prefix=f"checkpoint.{key}"
        ),
        next_checkpoint_run_steps=_optional_integer(
            runtime, "next_checkpoint_run_steps", prefix=f"checkpoint.{key}"
        ),
        next_logging_run_steps=_optional_integer(
            runtime, "next_logging_run_steps", prefix=f"checkpoint.{key}"
        ),
    )
    return result


def _optional_data_pipeline(
    payload: Mapping[object, object], key: str
) -> RLDataPipelinePayload | None:
    """Parse nullable replay state and strict schema-2 artifact references."""

    value = _required(payload, key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("RL data_pipeline_state has invalid schema.")
    pipeline = value
    expected_pipeline_keys = {"schema_version", "state", "artifacts"}
    if set(pipeline) != expected_pipeline_keys:
        missing = sorted(expected_pipeline_keys - set(pipeline))
        unexpected = sorted(str(item) for item in set(pipeline) - expected_pipeline_keys)
        raise ValueError(
            "RL data_pipeline_state keys must be exact; "
            f"missing={missing}, unexpected={unexpected}."
        )
    if pipeline.get("schema_version") != 2:
        raise ValueError("RL embedded data-pipeline schema must be 2; schema 1 is unsupported.")
    state = pipeline.get("state")
    artifacts = pipeline.get("artifacts")
    if not isinstance(state, Mapping) or not isinstance(artifacts, Mapping):
        raise ValueError("RL data-pipeline artifact must contain state and artifacts mappings.")
    artifact_descriptors: dict[str, RLDataPipelineArtifactPayload] = {}
    for raw_key, raw_value in artifacts.items():
        if not isinstance(raw_key, str) or _RL_ARTIFACT_KEY.fullmatch(raw_key) is None:
            raise ValueError(f"checkpoint.{key}.artifacts contains an invalid artifact key.")
        if raw_key in {".", ".."}:
            raise ValueError(f"checkpoint.{key}.artifacts contains a reserved artifact key.")
        descriptor = _mapping(raw_value, f"checkpoint.{key}.artifacts[{raw_key!r}]")
        expected_descriptor_keys = {"path", "copy_mode", "sha256"}
        if set(descriptor) != expected_descriptor_keys:
            missing = sorted(expected_descriptor_keys - set(descriptor))
            unexpected = sorted(str(item) for item in set(descriptor) - expected_descriptor_keys)
            raise ValueError(
                f"checkpoint.{key}.artifacts[{raw_key!r}] keys must be exact; "
                f"missing={missing}, unexpected={unexpected}."
            )
        path = descriptor.get("path")
        if not isinstance(path, str) or not _safe_relative_artifact_path(path):
            raise ValueError(f"checkpoint.{key}.artifacts[{raw_key!r}].path must be safe and relative.")
        if descriptor.get("copy_mode") != "byte_exact":
            raise ValueError(f"checkpoint.{key}.artifacts[{raw_key!r}].copy_mode is unsupported.")
        sha256 = descriptor.get("sha256")
        if not _is_lower_sha256(sha256):
            raise ValueError(f"checkpoint.{key}.artifacts[{raw_key!r}].sha256 is invalid.")
        artifact_descriptors[raw_key] = {
            "path": path,
            "copy_mode": "byte_exact",
            "sha256": cast(str, sha256),
        }
    return RLDataPipelinePayload(
        schema_version=2,
        state=_string_mapping_field(pipeline, "state", prefix=f"checkpoint.{key}"),
        artifacts=artifact_descriptors,
    )


_RL_ARTIFACT_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _is_lower_sha256(value: object) -> bool:
    """Return whether ``value`` is exactly a lowercase SHA-256 digest."""

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _safe_relative_artifact_path(value: str) -> bool:
    """Reject absolute, empty, and parent-escaping checkpoint paths."""

    if not value or PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute():
        return False
    parts = PurePosixPath(value).parts
    return value not in {".", ".."} and ".." not in parts


def _copy_policy_artifact(
    payload: Mapping[object, object],
    result: ILModelCheckpoint | ILFullCheckpoint | RLModelCheckpoint | RLFullCheckpoint,
) -> None:
    """Copy and narrow an optional portable-policy descriptor."""

    if "policy_artifact" in payload:
        result["policy_artifact"] = _string_mapping_field(payload, "policy_artifact")


def _schema_version(payload: Mapping[object, object], expected: int, workflow: str) -> int:
    """Require the exact schema version owned by one workflow."""

    value = _integer(payload, "schema_version")
    if value != expected:
        raise ValueError(f"unsupported {workflow} checkpoint schema {value!r}; expected {expected}; convert historical checkpoints once with the foundation migration tool.")
    return value


def _required(payload: Mapping[object, object], key: str, *, prefix: str = "checkpoint") -> object:
    """Return one required mapping field with a path-aware error."""

    if key not in payload:
        raise ValueError(f"{prefix} is missing required field {key!r}.")
    return payload[key]


def _mapping(value: object, path: str) -> Mapping[object, object]:
    """Require mapping semantics at one deserialization path."""

    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping, got {type(value).__name__}.")
    return value


def _mapping_field(
    payload: Mapping[object, object], key: str, *, prefix: str = "checkpoint"
) -> Mapping[object, object]:
    """Read one required mapping-valued field."""

    return _mapping(_required(payload, key, prefix=prefix), f"{prefix}.{key}")


def _string_mapping_field(
    payload: Mapping[object, object], key: str, *, prefix: str = "checkpoint"
) -> StateMapping:
    """Validate a string-keyed mapping without replacing its concrete type."""

    mapping = _mapping_field(payload, key, prefix=prefix)
    for raw_key in mapping:
        if not isinstance(raw_key, str):
            raise ValueError(f"{prefix}.{key} must use string keys.")
    return cast(StateMapping, mapping)


def _optional_string_mapping(
    payload: Mapping[object, object], key: str, *, prefix: str = "checkpoint"
) -> StateMapping | None:
    """Validate a nullable string-keyed mapping without replacing its type."""

    value = _required(payload, key, prefix=prefix)
    if value is None:
        return None
    mapping = _mapping(value, f"{prefix}.{key}")
    for raw_key in mapping:
        if not isinstance(raw_key, str):
            raise ValueError(f"{prefix}.{key} must use string keys.")
    return cast(StateMapping, mapping)


def parse_policy_transfer_state(value: object, field_name: str = "policy_state") -> PolicyTransferState:
    """Validate one complete canonical policy-transfer mapping.

    Args:
        value: Deserialized mapping containing full module tensors, a complete
            schema-1 normalizer state, and the canonical policy-config hash.
        field_name: Dotted path used in validation errors.

    Returns:
        A typed policy transfer mapping retaining detached-source tensor values.

    Raises:
        ValueError: If a required key, tensor, hash, or nested normalizer
            contract is malformed.
    """

    mapping = _mapping(value, field_name)
    expected = {"schema_version", "module_state", "normalizer_state", "policy_config_sha256"}
    if set(mapping) != expected:
        missing = sorted(expected - set(mapping))
        unexpected = sorted(str(key) for key in set(mapping) - expected)
        raise ValueError(f"{field_name} keys must be exact; missing={missing}, unexpected={unexpected}.")
    if mapping.get("schema_version") != 1:
        raise ValueError(f"{field_name}.schema_version must be 1.")
    raw_module = _mapping(mapping.get("module_state"), f"{field_name}.module_state")
    for key, tensor in raw_module.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{field_name}.module_state keys must be non-empty strings.")
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{field_name}.module_state[{key!r}] must be a Tensor.")
    policy_hash = mapping.get("policy_config_sha256")
    if (
        not isinstance(policy_hash, str)
        or len(policy_hash) != 64
        or any(character not in "0123456789abcdef" for character in policy_hash)
    ):
        raise ValueError(f"{field_name}.policy_config_sha256 must be a lowercase SHA-256 hex string.")
    normalizer = parse_normalizer_state(mapping.get("normalizer_state"), f"{field_name}.normalizer_state")
    module_state: dict[str, torch.Tensor] = {}
    for key, tensor in raw_module.items():
        if isinstance(key, str) and isinstance(tensor, torch.Tensor):
            module_state[key] = tensor
    return {
        "schema_version": 1,
        "module_state": module_state,
        "normalizer_state": normalizer,
        "policy_config_sha256": policy_hash,
    }


def _parse_policy_transfer_field(
    payload: Mapping[object, object], key: str, *, prefix: str = "checkpoint"
) -> PolicyTransferState:
    """Parse one required policy-transfer field in a checkpoint."""

    return parse_policy_transfer_state(_required(payload, key, prefix=prefix), f"{prefix}.{key}")


def _optional_policy_transfer_field(
    payload: Mapping[object, object], key: str, *, prefix: str = "checkpoint"
) -> PolicyTransferState | None:
    """Parse one nullable policy-transfer field in a checkpoint."""

    value = _required(payload, key, prefix=prefix)
    return None if value is None else parse_policy_transfer_state(value, f"{prefix}.{key}")


def _string(payload: Mapping[object, object], key: str, *, prefix: str = "checkpoint") -> str:
    """Read one required string field."""

    value = _required(payload, key, prefix=prefix)
    if not isinstance(value, str):
        raise ValueError(f"{prefix}.{key} must be a string, got {type(value).__name__}.")
    return value


def _nonempty_string(payload: Mapping[object, object], key: str) -> str:
    """Read one required non-empty checkpoint string field."""

    value = _string(payload, key)
    if not value:
        raise ValueError(f"checkpoint.{key} must be non-empty.")
    return value


def _integer(payload: Mapping[object, object], key: str, *, prefix: str = "checkpoint") -> int:
    """Read one required non-boolean integer field."""

    value = _required(payload, key, prefix=prefix)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{prefix}.{key} must be an integer, got {type(value).__name__}.")
    return value


def _optional_integer(
    payload: Mapping[object, object], key: str, *, prefix: str = "checkpoint"
) -> int | None:
    """Read one required nullable integer field."""

    value = _required(payload, key, prefix=prefix)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{prefix}.{key} must be an integer or null, got {type(value).__name__}.")
    return value


def _sha256(payload: Mapping[object, object], key: str) -> str:
    """Parse a required public-envelope SHA field.

    Args:
        payload: Deserialized checkpoint mapping.
        key: Required SHA256 field name.
    Returns:
        Valid digest; absent or malformed values fail before state restoration.
    """
    value = _optional_sha256(payload, key)
    if value is None:
        raise ValueError(f"checkpoint.{key} requires a SHA256 value.")
    return value


def _optional_sha256(payload: Mapping[object, object], key: str) -> str | None:
    """Validate an optional lowercase SHA-256 evidence field."""

    if key not in payload:
        return None
    value = payload[key]
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"checkpoint.{key} must be a lowercase SHA-256 hex string.")
    return value


def _floating(payload: Mapping[object, object], key: str) -> float:
    """Read one required finite-schema numeric field as float."""

    value = _required(payload, key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"checkpoint.{key} must be numeric, got {type(value).__name__}.")
    return float(value)


def _finite_float(payload: Mapping[object, object], key: str, *, prefix: str) -> float:
    """Read one required finite numeric field as a Python float."""

    value = _required(payload, key, prefix=prefix)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{prefix}.{key} must be numeric, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{prefix}.{key} must be finite.")
    return result


def _tensor(payload: Mapping[object, object], key: str) -> torch.Tensor:
    """Read one required Tensor field."""

    value = _required(payload, key)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"checkpoint.{key} must be a Tensor, got {type(value).__name__}.")
    return value


def _optional_tensor_list(payload: Mapping[object, object], key: str) -> list[torch.Tensor] | None:
    """Read required nullable CUDA RNG Tensor states."""

    value = _required(payload, key)
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(item, torch.Tensor) for item in value):
        raise ValueError(f"checkpoint.{key} must be a list of Tensors or null.")
    return value


def _topk_state(payload: Mapping[object, object], key: str) -> list[tuple[float, str]]:
    """Parse checkpoint ranking entries as numeric-score/name pairs."""

    value = _required(payload, key)
    if not isinstance(value, list):
        raise ValueError(f"checkpoint.{key} must be a list.")
    result: list[tuple[float, str]] = []
    for item in value:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not isinstance(item[0], (int, float))
            or isinstance(item[0], bool)
            or not isinstance(item[1], str)
        ):
            raise ValueError(f"checkpoint.{key} entries must be numeric-score/string-name pairs.")
        result.append((float(item[0]), item[1]))
    return result


def _python_random_state(payload: Mapping[object, object], key: str) -> PythonRandomState:
    """Validate the public tuple shape returned by ``random.getstate``."""

    value = _required(payload, key)
    if (
        not isinstance(value, tuple)
        or len(value) != 3
        or not isinstance(value[0], int)
        or not isinstance(value[1], tuple)
        or not all(isinstance(item, int) for item in value[1])
        or (value[2] is not None and not isinstance(value[2], float))
    ):
        raise ValueError(f"checkpoint.{key} is not a valid Python random state tuple.")
    return cast(PythonRandomState, value)


def _numpy_random_state(payload: Mapping[object, object], key: str) -> NumpyRandomState:
    """Validate the five-field legacy NumPy RNG state tuple."""

    value = _required(payload, key)
    if (
        not isinstance(value, tuple)
        or len(value) != 5
        or not isinstance(value[0], str)
        or not isinstance(value[1], np.ndarray)
        or value[1].dtype != np.dtype(np.uint32)
        or value[1].ndim != 1
        or not isinstance(value[2], int)
        or not isinstance(value[3], int)
        or not isinstance(value[4], float)
    ):
        raise ValueError(f"checkpoint.{key} is not a valid NumPy random state tuple.")
    return cast(NumpyRandomState, value)


__all__ = [
    "CheckpointPayload",
    "ILCheckpointPayload",
    "ILFullCheckpoint",
    "IL_MODEL_SCHEMA_VERSION",
    "ILModelCheckpoint",
    "IL_SCHEMA_VERSION",
    "NumpyRandomState",
    "PolicyTransferState",
    "RLCheckpointPayload",
    "RLDataPipelinePayload",
    "RLFullCheckpoint",
    "RLGlobalRNGStatePayload",
    "RLModelCheckpoint",
    "RLProgressPayload",
    "RLRuntimeStatePayload",
    "RL_SCHEMA_VERSION",
    "StateMapping",
    "parse_policy_transfer_state",
    "parse_checkpoint_payload",
]
