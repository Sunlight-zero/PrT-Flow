"""Neutral versioned policy-artifact descriptors and config hashing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast


PolicyArtifactState = Literal["online", "ema"]
PolicyArtifactConfigKey = Literal["config", "resolved_config"]


@dataclass(frozen=True)
class PolicyArtifactTemplate:
    """Composition-owned artifact metadata without a config hash.

    Args:
        schema_version: Descriptor schema version understood by the codec.
        codec: Registered portable-policy codec identifier.
        config_key: Checkpoint key containing the complete resolved config.
        default_state: State selected when the evaluator does not receive a
            state override; only ``online`` or ``ema`` are allowed.
        state_paths: Finite names to checkpoint paths for available Actor
            states. Paths use the explicit dotted forms declared by a codec.
    """

    schema_version: int
    codec: str
    config_key: PolicyArtifactConfigKey
    default_state: PolicyArtifactState
    state_paths: Mapping[PolicyArtifactState, str]

    def __post_init__(self) -> None:
        """Validate the neutral descriptor shape before finalization."""

        if self.schema_version <= 0:
            raise ValueError("policy artifact schema_version must be positive.")
        if not self.codec:
            raise ValueError("policy artifact codec must be non-empty.")
        if self.config_key not in {"config", "resolved_config"}:
            raise ValueError(f"unsupported policy artifact config_key {self.config_key!r}.")
        if self.default_state not in {"online", "ema"}:
            raise ValueError(f"unsupported policy artifact default_state {self.default_state!r}.")
        if not self.state_paths:
            raise ValueError("policy artifact state_paths must not be empty.")
        for state, path in self.state_paths.items():
            if state not in {"online", "ema"} or not path:
                raise ValueError("policy artifact state_paths must contain non-empty online/ema paths.")


@dataclass(frozen=True)
class PolicyArtifactDescriptor:
    """Final checkpoint descriptor with a hash over immutable config truth."""

    schema_version: int
    codec: str
    config_key: PolicyArtifactConfigKey
    config_sha256: str
    default_state: PolicyArtifactState
    state_paths: Mapping[PolicyArtifactState, str]

    def to_mapping(self) -> dict[str, object]:
        """Return the JSON/checkpoint representation of the descriptor."""

        return {
            "schema_version": self.schema_version,
            "codec": self.codec,
            "config_key": self.config_key,
            "config_sha256": self.config_sha256,
            "default_state": self.default_state,
            "state_paths": dict(self.state_paths),
        }


def finalize_policy_artifact(
    template: PolicyArtifactTemplate,
    config: Mapping[str, object],
    payload: Mapping[str, object],
) -> PolicyArtifactDescriptor:
    """Finalize and validate one checkpoint's portable Actor descriptor.

    Args:
        template: Composition-owned descriptor without a hash.
        config: Complete resolved config stored under ``template.config_key``.
        payload: Checkpoint payload used to verify declared state paths exist.

    Returns:
        Final descriptor containing the canonical JSON SHA-256 hash and only
        state paths present in this payload.

    Raises:
        ValueError: If config/state metadata is incomplete or malformed.
    """

    if template.config_key == "config":
        config_key = "config"
    else:
        config_key = "resolved_config"
    if config_key not in payload:
        raise ValueError(f"portable policy checkpoint is missing {config_key!r}.")
    stored_config = payload[config_key]
    if not isinstance(stored_config, Mapping):
        raise ValueError(f"portable policy checkpoint {config_key!r} must be a mapping.")
    if canonical_config_sha256(stored_config) != canonical_config_sha256(config):
        raise ValueError("portable policy descriptor config does not match checkpoint config.")

    present: dict[PolicyArtifactState, str] = {}
    for state, path in template.state_paths.items():
        if _get_dotted(payload, path) is not None:
            present[state] = path
    if template.default_state not in present:
        raise ValueError(
            f"portable policy checkpoint is missing default {template.default_state!r} state path "
            f"{template.state_paths.get(template.default_state)!r}."
        )
    return PolicyArtifactDescriptor(
        schema_version=template.schema_version,
        codec=template.codec,
        config_key=template.config_key,
        config_sha256=canonical_config_sha256(config),
        default_state=template.default_state,
        state_paths=present,
    )


def canonical_config_sha256(config: Mapping[str, object]) -> str:
    """Hash a config mapping using canonical JSON serialization."""

    encoded = json.dumps(_jsonable(config), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def descriptor_from_mapping(value: object) -> PolicyArtifactDescriptor:
    """Parse and validate a checkpoint descriptor mapping."""

    if not isinstance(value, Mapping):
        raise ValueError("policy_artifact must be a mapping.")
    schema_version = value.get("schema_version")
    codec = value.get("codec")
    config_key = value.get("config_key")
    config_sha256 = value.get("config_sha256")
    default_state = value.get("default_state")
    state_paths = value.get("state_paths")
    if (
        not isinstance(schema_version, int)
        or schema_version <= 0
        or not isinstance(codec, str)
        or not codec
        or not isinstance(config_key, str)
    ):
        raise ValueError("policy_artifact schema_version, codec, and config_key are required.")
    if config_key not in {"config", "resolved_config"}:
        raise ValueError(f"unsupported policy_artifact config_key {config_key!r}.")
    if (
        not isinstance(config_sha256, str)
        or len(config_sha256) != 64
        or any(character not in "0123456789abcdef" for character in config_sha256.lower())
    ):
        raise ValueError("policy_artifact.config_sha256 must be a SHA-256 hex string.")
    if default_state not in {"online", "ema"} or not isinstance(state_paths, Mapping):
        raise ValueError("policy_artifact default_state/state_paths are invalid.")
    normalized_paths: dict[PolicyArtifactState, str] = {}
    for state, path in state_paths.items():
        if state not in {"online", "ema"} or not isinstance(path, str) or not path:
            raise ValueError("policy_artifact state_paths contain an invalid state/path.")
        normalized_paths[state] = path
    return PolicyArtifactDescriptor(
        schema_version=schema_version,
        codec=codec,
        config_key=config_key,  # type: ignore[arg-type]
        config_sha256=config_sha256,
        default_state=cast(PolicyArtifactState, default_state),
        state_paths=normalized_paths,
    )


def resolve_dotted_mapping(root: Mapping[str, object], path: str) -> object:
    """Resolve one finite dotted mapping path without string reflection."""

    if not path or path.startswith(".") or path.endswith("."):
        raise ValueError(f"invalid artifact state path {path!r}.")
    return _get_dotted(root, path)


def _get_dotted(root: Mapping[str, object], path: str) -> object:
    value: object = root
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def _jsonable(value: object) -> object:
    """Convert config-only values into deterministic JSON-compatible values."""

    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported value in canonical config: {type(value).__name__}")


__all__ = [
    "PolicyArtifactDescriptor",
    "PolicyArtifactTemplate",
    "canonical_config_sha256",
    "descriptor_from_mapping",
    "finalize_policy_artifact",
    "resolve_dotted_mapping",
]
