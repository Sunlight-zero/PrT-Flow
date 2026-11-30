"""RL checkpoint schema and artifact path validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Mapping, cast, overload

from dp_modified.core.checkpoint_types import (
    RLCheckpointPayload,
    RLFullCheckpoint,
    RLModelCheckpoint,
    RL_SCHEMA_VERSION as RL_SCHEMA_VERSION,
    parse_checkpoint_payload,
)


@overload
def require_rl_payload(
    payload: Mapping[str, object],
    *,
    checkpoint_kind: Literal["full_state"],
) -> RLFullCheckpoint: ...


@overload
def require_rl_payload(
    payload: Mapping[str, object],
    *,
    checkpoint_kind: Literal["model"],
) -> RLModelCheckpoint: ...


@overload
def require_rl_payload(
    payload: Mapping[str, object],
    *,
    checkpoint_kind: None = None,
) -> RLCheckpointPayload: ...


def require_rl_payload(
    payload: Mapping[str, object],
    *,
    checkpoint_kind: str | None = None,
) -> RLCheckpointPayload:
    """Validate explicit RL workflow/schema metadata before dispatch.

    Args:
        payload: Deserialized checkpoint mapping.
        checkpoint_kind: Optional required ``model`` or ``full_state`` kind.

    Returns:
        The same payload narrowed to the named RL checkpoint union.

    Raises:
        ValueError: If workflow, version, algorithm, or kind metadata is
            missing or incompatible.
    """

    if payload.get("workflow") != "rl":
        raise ValueError(f"checkpoint workflow must be 'rl', got {payload.get('workflow')!r}.")
    if payload.get("schema_version") != RL_SCHEMA_VERSION:
        raise ValueError(f"unsupported RL checkpoint schema {payload.get('schema_version')!r}; run the one-shot RL foundation checkpoint converter.")
    algorithm = payload.get("algorithm")
    if not isinstance(algorithm, str) or not algorithm:
        raise ValueError("RL checkpoint is missing algorithm metadata.")
    parsed = parse_checkpoint_payload(payload)
    if parsed["workflow"] != "rl":
        raise ValueError(f"checkpoint workflow must be 'rl', got {parsed['workflow']!r}.")
    actual = parsed["checkpoint_kind"]
    if checkpoint_kind is not None and actual != checkpoint_kind:
        raise ValueError(f"expected RL checkpoint_kind={checkpoint_kind!r}, got {actual!r}.")
    return cast(RLCheckpointPayload, parsed)


def resolve_artifact(run_dir: Path, reference: object) -> Path:
    """Resolve an existing run-relative artifact and prevent path escape.

    Args:
        run_dir: Root directory that owns the checkpoint and its artifacts.
        reference: Non-empty relative path stored in the checkpoint.

    Returns:
        Resolved existing artifact path inside ``run_dir``.

    Raises:
        ValueError: If the reference is absolute, empty, or escapes the run.
        FileNotFoundError: If the validated artifact does not exist.
    """

    if not isinstance(reference, str) or not reference:
        raise ValueError("checkpoint artifact reference must be a non-empty relative string.")
    if Path(reference).is_absolute():
        raise ValueError(f"checkpoint artifact reference must be relative: {reference!r}")
    root = run_dir.resolve()
    path = (root / reference).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"checkpoint artifact escapes run directory: {reference!r}")
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint artifact does not exist: {path}")
    return path
