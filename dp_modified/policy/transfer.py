"""Atomic, algorithm-neutral policy and normalizer transfer helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import struct

import torch
from torch import nn

from dp_modified.core.checkpoint_types import PolicyTransferState, parse_policy_transfer_state
from dp_modified.data.normalizer import Normalizer, NormalizerState, TensorStatsState
from dp_modified.experiment.policy_config import PolicyBuildConfig, policy_config_sha256
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy


@dataclass(frozen=True)
class ModuleStateComparison:
    """Explicit target/source module-state compatibility results."""

    loaded: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    shape_mismatch: tuple[str, ...]
    dtype_mismatch: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        """Return whether every source/target tensor can be copied safely."""

        return not self.missing and not self.unexpected and not self.shape_mismatch and not self.dtype_mismatch


@dataclass(frozen=True)
class PolicyTransferLoadResult:
    """Evidence returned after a canonical policy transfer load."""

    source_policy_config_sha256: str
    target_policy_config_sha256: str
    config_hash_match: bool
    strict: bool
    loaded: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    shape_mismatch: tuple[str, ...]
    dtype_mismatch: tuple[str, ...]
    policy_state_sha256: str
    encoder_state_sha256: str
    backbone_state_sha256: str
    process_state_sha256: str
    action_head_state_sha256: str
    normalizer_state_sha256: str


def build_policy_transfer_state(
    policy: VisuomotorPolicy, policy_config: PolicyBuildConfig
) -> PolicyTransferState:
    """Build full module-plus-normalizer transfer state for one policy.

    Args:
        policy: Canonical ``VisuomotorPolicy`` whose complete module state,
            including encoder/backbone/process parameters and buffers, is
            serialized as detached CPU tensors.
        policy_config: Canonical horizon/model configuration used to bind the
            state to a construction contract.

    Returns:
        Schema-1 transfer state.  It contains no optimizer, critic, scheduler,
        replay, RNG, or RL lifecycle data.
    """

    module_state = _clone_module_state(policy.state_dict())
    normalizer_state = policy.normalizer.state_dict()
    return {
        "schema_version": 1,
        "module_state": module_state,
        "normalizer_state": normalizer_state,
        "policy_config_sha256": policy_config_sha256(policy_config),
    }


def load_policy_transfer_state(
    policy: VisuomotorPolicy,
    policy_config: PolicyBuildConfig,
    state: Mapping[str, object],
    *,
    strict: bool,
) -> PolicyTransferLoadResult:
    """Parse, compare, and atomically load complete policy transfer state.

    Args:
        policy: Canonical target policy.  It is not mutated until the source
            module state and complete normalizer have passed validation.
        policy_config: Target canonical horizon/model configuration.
        state: Serialized transfer mapping containing full module tensors and a
            complete normalizer state.
        strict: Require exact policy-config hash and exact module key/shape/dtype
            compatibility.  Non-strict mode only relaxes those module/config
            mismatches; a valid normalizer still replaces the target in full.

    Returns:
        Structured load and independent component-hash evidence.

    Raises:
        ValueError: If schema/workflow/hash/normalizer parsing fails, strict
            compatibility fails, or a module state cannot be copied.
    """

    parsed = parse_policy_transfer_state(state)
    source_module = parsed["module_state"]
    comparison = compare_module_state(policy.state_dict(), source_module)
    target_hash = policy_config_sha256(policy_config)
    source_hash = parsed["policy_config_sha256"]
    config_match = source_hash == target_hash
    if strict and not config_match:
        raise ValueError(
            "policy transfer policy_config_sha256 mismatch: "
            f"source={source_hash}, target={target_hash}."
        )
    if strict and not comparison.compatible:
        raise ValueError(_comparison_error("strict policy transfer module mismatch", comparison))

    # ``load_module_and_normalizer_state`` stages both sides before touching
    # either target.  This is important for non-strict loads too: a compatible
    # prefix must not be installed when a later tensor has unsupported copy
    # semantics.
    load_module_and_normalizer_state(
        policy,
        policy.normalizer,
        source_module,
        parsed["normalizer_state"],
        strict=strict,
    )
    return PolicyTransferLoadResult(
        source_policy_config_sha256=source_hash,
        target_policy_config_sha256=target_hash,
        config_hash_match=config_match,
        strict=strict,
        loaded=comparison.loaded,
        missing=comparison.missing,
        unexpected=comparison.unexpected,
        shape_mismatch=comparison.shape_mismatch,
        dtype_mismatch=comparison.dtype_mismatch,
        policy_state_sha256=hash_tensor_mapping(policy.state_dict()),
        encoder_state_sha256=hash_tensor_mapping(_prefix_state(policy.state_dict(), "encoder.")),
        backbone_state_sha256=hash_tensor_mapping(_prefix_state(policy.state_dict(), "backbone.")),
        process_state_sha256=hash_tensor_mapping(_prefix_state(policy.state_dict(), "process.")),
        action_head_state_sha256=hash_tensor_mapping(
            _prefix_state(policy.state_dict(), "action_head.")
        ),
        normalizer_state_sha256=hash_normalizer_state(parsed["normalizer_state"]),
    )


_BLOCK_TRIANGULAR_CONDITION_TRANSFER_SUFFIXES = frozenset(
    {
        "observation_projection.weight",
        "observation_projection.bias",
        "memory_position",
        "condition_mlp.0.weight",
        "condition_mlp.0.bias",
        "condition_mlp.2.weight",
        "condition_mlp.2.bias",
        # These are coordinate-free Transformer parameters. They are safe to
        # copy because the source and each target branch have the same d_model,
        # layer count, attention geometry, and decoder semantics. Action
        # positions, rotations, and flow output heads remain excluded.
        "scalar_projection.weight",
        "scalar_projection.bias",
        "final_norm.weight",
        "final_norm.bias",
    }
)


def compare_module_state(
    target_state: Mapping[str, torch.Tensor], source_state: Mapping[str, object]
) -> ModuleStateComparison:
    """Compare module keys, tensor shapes, and dtypes without mutation."""

    target_keys = set(target_state)
    source_keys = set(source_state)
    missing = tuple(sorted(target_keys - source_keys))
    unexpected = tuple(sorted(source_keys - target_keys))
    loaded: list[str] = []
    shape_mismatch: list[str] = []
    dtype_mismatch: list[str] = []
    for key in sorted(target_keys & source_keys):
        source = source_state[key]
        target = target_state[key]
        if not isinstance(source, torch.Tensor):
            unexpected = tuple(sorted((*unexpected, key)))
            continue
        if tuple(source.shape) != tuple(target.shape):
            shape_mismatch.append(key)
        elif source.dtype != target.dtype:
            dtype_mismatch.append(key)
        else:
            loaded.append(key)
    return ModuleStateComparison(
        loaded=tuple(loaded),
        missing=missing,
        unexpected=unexpected,
        shape_mismatch=tuple(shape_mismatch),
        dtype_mismatch=tuple(dtype_mismatch),
    )


def load_module_state(
    module: nn.Module, source_state: Mapping[str, object], *, strict: bool = True
) -> ModuleStateComparison:
    """Atomically copy a raw module state after explicit compatibility checks."""

    comparison = compare_module_state(module.state_dict(), source_state)
    if strict and not comparison.compatible:
        raise ValueError(_comparison_error("strict module state mismatch", comparison))
    target_state = module.state_dict()
    staged = _stage_module_state(target_state, source_state, comparison)
    _commit_staged_module_state(target_state, staged)
    return comparison


def load_module_and_normalizer_state(
    module: nn.Module,
    normalizer: Normalizer,
    source_state: Mapping[str, object],
    normalizer_state: NormalizerState,
    *,
    strict: bool = True,
) -> ModuleStateComparison:
    """Atomically load module tensors and a normalizer as one transaction.

    Args:
        module: Target module whose state-dict tensors are replaced in place.
        normalizer: Ordinary target normalizer replaced only after all module
            tensor copies have been staged successfully.
        source_state: Source module mapping. Matching tensors must have the
            target shape and dtype; CPU-to-device copies are staged on the
            target device before commit.
        normalizer_state: Validated schema-1 normalizer state. It is
            materialized into an independent candidate before any target
            mutation.
        strict: Require exact module keys, shapes, and dtypes. Non-strict mode
            keeps only compatible matching module keys, but never relaxes
            tensor layout/copy or normalizer validation.

    Returns:
        The module compatibility comparison for the attempted transaction.

    Raises:
        ValueError: If strict compatibility, tensor layout/copy semantics, or
            normalizer materialization is invalid. Any target mutation made
            before an unexpected commit exception is rolled back.
    """

    comparison = compare_module_state(module.state_dict(), source_state)
    if strict and not comparison.compatible:
        raise ValueError(_comparison_error("strict module state mismatch", comparison))
    # The candidate load validates and clones the complete normalizer without
    # touching the caller-owned object. Direct attribute swapping at commit
    # time makes the module/normalizer boundary one transaction.
    candidate = Normalizer()
    candidate.load_state_dict(normalizer_state)
    target_state = module.state_dict()
    staged = _stage_module_state(target_state, source_state, comparison)
    _commit_staged_module_state(
        target_state,
        staged,
        normalizer=normalizer,
        replacement=candidate,
    )
    return comparison


def _stage_module_state(
    target_state: Mapping[str, torch.Tensor],
    source_state: Mapping[str, object],
    comparison: ModuleStateComparison,
) -> dict[str, torch.Tensor]:
    """Materialize every compatible source tensor before target mutation."""

    staged: dict[str, torch.Tensor] = {}
    for key in comparison.loaded:
        source = source_state.get(key)
        target = target_state[key]
        if not isinstance(source, torch.Tensor):
            raise ValueError(f"module state source tensor disappeared for {key!r}.")
        if source.is_meta or target.is_meta:
            raise ValueError(f"module state tensor {key!r} cannot load a meta tensor.")
        if source.layout != torch.strided or target.layout != torch.strided:
            raise ValueError(
                f"module state tensor {key!r} uses unsupported layout: "
                f"source={source.layout}, target={target.layout}."
            )
        try:
            materialized = torch.empty_like(target, memory_format=torch.preserve_format)
            materialized.copy_(source)
        except (RuntimeError, TypeError) as error:
            raise ValueError(f"module state tensor {key!r} cannot be copied safely.") from error
        staged[key] = materialized
    return staged


def _commit_staged_module_state(
    target_state: Mapping[str, torch.Tensor],
    staged: Mapping[str, torch.Tensor],
    *,
    normalizer: Normalizer | None = None,
    replacement: Normalizer | None = None,
) -> None:
    """Commit staged tensors with rollback for unexpected commit failures."""

    if (normalizer is None) != (replacement is None):
        raise ValueError("normalizer and replacement must be provided together.")
    snapshots: dict[str, torch.Tensor] = {}
    for key in staged:
        target = target_state[key]
        if target.is_meta or target.layout != torch.strided:
            raise ValueError(f"module state tensor {key!r} has unsupported target storage.")
        snapshots[key] = target.detach().clone()
    previous_obs_stats = None if normalizer is None else normalizer.obs_stats
    previous_action_stats = None if normalizer is None else normalizer.action_stats
    try:
        with torch.no_grad():
            for key, value in staged.items():
                target_state[key].copy_(value)
        if normalizer is not None and replacement is not None:
            normalizer.obs_stats = replacement.obs_stats
            normalizer.action_stats = replacement.action_stats
    except BaseException:
        with torch.no_grad():
            for key, value in snapshots.items():
                target_state[key].copy_(value)
        if normalizer is not None:
            assert previous_obs_stats is not None
            normalizer.obs_stats = previous_obs_stats
            normalizer.action_stats = previous_action_stats
        raise


def hash_tensor_mapping(state: Mapping[str, torch.Tensor]) -> str:
    """Hash sorted tensor keys, dtype, shape, and bytes with SHA-256."""

    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"state hash requires Tensor value for {key!r}.")
        _update_text(digest, key)
        _update_text(digest, str(tensor.dtype))
        digest.update(struct.pack("<Q", tensor.ndim))
        for dimension in tensor.shape:
            digest.update(struct.pack("<q", int(dimension)))
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(struct.pack("<Q", len(raw)))
        digest.update(raw)
    return digest.hexdigest()


def hash_normalizer_state(state: NormalizerState) -> str:
    """Hash complete normalizer schema, keys, tensor metadata, and bytes."""

    digest = hashlib.sha256()
    _update_text(digest, str(state["schema_version"]))
    for key in sorted(state["obs_stats"]):
        _update_text(digest, f"obs_stats.{key}")
        _update_stats(digest, state["obs_stats"][key])
    _update_text(digest, "action_stats")
    action = state["action_stats"]
    if action is None:
        _update_text(digest, "none")
    else:
        _update_stats(digest, action)
    return digest.hexdigest()


def _update_stats(digest: hashlib._Hash, stats: TensorStatsState) -> None:
    """Add one serialized TensorStats record to an existing digest."""

    for name in ("mean", "std", "scale", "offset"):
        _update_text(digest, name)
        value = stats[name]
        if value is None:
            _update_text(digest, "none")
            continue
        _update_text(digest, str(value.dtype))
        digest.update(struct.pack("<Q", value.ndim))
        for dimension in value.shape:
            digest.update(struct.pack("<q", int(dimension)))
        raw = value.detach().cpu().contiguous().numpy().tobytes()
        digest.update(struct.pack("<Q", len(raw)))
        digest.update(raw)


def _clone_module_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Clone a complete module state to detached CPU tensors."""

    result: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError("policy module state must map string keys to tensors.")
        result[key] = value.detach().cpu().clone()
    return result


def _prefix_state(state: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """Return a component state with its public prefix removed."""

    return {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}


def _comparison_error(label: str, comparison: ModuleStateComparison) -> str:
    """Format deterministic module mismatch evidence."""

    return (
        f"{label}: missing={list(comparison.missing)!r}, "
        f"unexpected={list(comparison.unexpected)!r}, "
        f"shape_mismatch={list(comparison.shape_mismatch)!r}, "
        f"dtype_mismatch={list(comparison.dtype_mismatch)!r}."
    )


def _update_text(digest: hashlib._Hash, value: str) -> None:
    """Add length-delimited UTF-8 text to a digest."""

    encoded = value.encode("utf-8")
    digest.update(struct.pack("<Q", len(encoded)))
    digest.update(encoded)


__all__ = [
    "ModuleStateComparison",
    "PolicyTransferLoadResult",
    "build_policy_transfer_state",
    "compare_module_state",
    "hash_normalizer_state",
    "hash_tensor_mapping",
    "load_module_and_normalizer_state",
    "load_module_state",
    "load_policy_transfer_state",
]
