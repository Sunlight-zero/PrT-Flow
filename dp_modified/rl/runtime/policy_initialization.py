"""Algorithm-neutral optional IL initialization for RL policy construction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import torch

from dp_modified.core.checkpoint_types import ILCheckpointPayload, parse_policy_transfer_state
from dp_modified.core.file_integrity import require_file_sha256, sha256_file
from dp_modified.experiment.policy_config import (
    PolicyBuildConfig,
    parse_policy_build_config,
    policy_config_mapping,
    policy_config_sha256,
)
from dp_modified.policy.transfer import (
    ModuleStateComparison,
    hash_normalizer_state,
    hash_tensor_mapping,
    load_policy_transfer_state,
)
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy
from dp_modified.training.checkpoint import load_checkpoint


@dataclass(frozen=True)
class PolicyInitializationOptions:
    """Resolved optional IL policy initialization settings for an RL run."""

    checkpoint: Path
    checkpoint_sha256: str | None = None
    state: Literal["online", "ema"] = "ema"
    strict: bool = True
    report_path: Path | None = None


@dataclass(frozen=True)
class PolicyInitializationReport:
    """Machine-readable evidence produced by one complete policy load."""

    source: str
    source_sha256: str
    state: Literal["online", "ema"]
    strict: bool
    source_policy_config_sha256: str
    target_policy_config_sha256: str
    config_hash_match: bool
    config_diff: tuple[str, ...]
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
    failure_reason: str | None = None
    checkpoint_policy_config_sha256: str | None = None

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable initialization report mapping."""

        return {
            "source": self.source,
            "source_sha256": self.source_sha256,
            "state": self.state,
            "strict": self.strict,
            "source_policy_config_sha256": self.source_policy_config_sha256,
            "target_policy_config_sha256": self.target_policy_config_sha256,
            "config_hash_match": self.config_hash_match,
            "config_diff": list(self.config_diff),
            "loaded": list(self.loaded),
            "missing": list(self.missing),
            "unexpected": list(self.unexpected),
            "shape_mismatch": list(self.shape_mismatch),
            "dtype_mismatch": list(self.dtype_mismatch),
            "policy_state_sha256": self.policy_state_sha256,
            "encoder_state_sha256": self.encoder_state_sha256,
            "backbone_state_sha256": self.backbone_state_sha256,
            "process_state_sha256": self.process_state_sha256,
            "action_head_state_sha256": self.action_head_state_sha256,
            "normalizer_state_sha256": self.normalizer_state_sha256,
            "failure_reason": self.failure_reason,
            "checkpoint_policy_config_sha256": self.checkpoint_policy_config_sha256,
        }


def initialize_policy_from_il(
    options: PolicyInitializationOptions,
    policy: VisuomotorPolicy,
    policy_config: PolicyBuildConfig,
) -> PolicyInitializationReport:
    """Load a complete online/EMA IL policy and normalizer before RL adaptation.

    Args:
        options: Explicit IL checkpoint, optional file digest, selected state,
            strictness, and report path.
        policy: Fresh canonical target policy.  It is only mutated after the
            selected transfer state has passed all source/config/module checks.
        policy_config: Target canonical horizon/model configuration.

    Returns:
        Initialization evidence containing source/config/module/normalizer
        hashes and all compatible or mismatching module keys.  A report file is
        written when ``options.report_path`` is set.

    Raises:
        ValueError: If the checkpoint is not new IL schema, the requested EMA
            is absent, the digest/config/module contract fails, or strict mode
            rejects a mismatch.
    """

    source_sha256 = (
        sha256_file(options.checkpoint, label="IL checkpoint")
        if options.checkpoint_sha256 is None
        else require_file_sha256(options.checkpoint, options.checkpoint_sha256, label="policy_init checkpoint")
    )
    checkpoint = load_checkpoint(options.checkpoint, map_location="cpu")
    if checkpoint["workflow"] != "il":
        raise ValueError(
            "policy_init.checkpoint must be an IL checkpoint, "
            f"got workflow={checkpoint['workflow']!r}."
        )
    selected_state = _selected_state(checkpoint, options.state)
    source_config = checkpoint["config"]
    source_hash = selected_state["policy_config_sha256"]
    target_hash = policy_config_sha256(policy_config)
    try:
        source_policy_config = parse_policy_build_config(source_config, required=True)
    except ValueError as error:
        comparison = _compare_transfer_modules(policy, selected_state)
        report = _failure_report(
            options,
            policy,
            selected_state,
            source_sha256=source_sha256,
            target_hash=target_hash,
            config_diff=(),
            comparison=comparison,
            failure_reason="source_checkpoint_config_mismatch",
            checkpoint_policy_config_sha256=None,
        )
        _write_report(options.report_path, report)
        raise ValueError(
            "source_checkpoint_config_mismatch: checkpoint.config is not a valid canonical policy config."
        ) from error
    if source_policy_config is None:
        raise AssertionError("required source policy config unexpectedly parsed as None")
    checkpoint_hash = policy_config_sha256(source_policy_config)
    config_diff = _config_diff(policy_config_mapping(source_policy_config), policy_config_mapping(policy_config))
    if source_hash != checkpoint_hash:
        comparison = _compare_transfer_modules(policy, selected_state)
        report = _failure_report(
            options,
            policy,
            selected_state,
            source_sha256=source_sha256,
            target_hash=target_hash,
            config_diff=config_diff,
            comparison=comparison,
            failure_reason="source_checkpoint_config_mismatch",
            checkpoint_policy_config_sha256=checkpoint_hash,
        )
        _write_report(options.report_path, report)
        raise ValueError(
            "source_checkpoint_config_mismatch: selected transfer hash does not match "
            f"checkpoint.config; transfer={source_hash}, checkpoint={checkpoint_hash}."
        )
    module_comparison = _compare_transfer_modules(policy, selected_state)
    if options.strict and source_hash != target_hash:
        report = _failure_report(
            options,
            policy,
            selected_state,
            source_sha256=source_sha256,
            target_hash=target_hash,
            config_diff=config_diff,
            comparison=module_comparison,
            failure_reason="source_target_config_mismatch",
            checkpoint_policy_config_sha256=checkpoint_hash,
        )
        _write_report(options.report_path, report)
        raise ValueError(
            "source_target_config_mismatch: policy_init policy_config_sha256 mismatch: "
            f"source={source_hash}, target={target_hash}; config_diff={list(config_diff)!r}."
        )
    if options.strict and not module_comparison.compatible:
        report = _failure_report(
            options,
            policy,
            selected_state,
            source_sha256=source_sha256,
            target_hash=target_hash,
            config_diff=config_diff,
            comparison=module_comparison,
            failure_reason="source_target_module_mismatch",
            checkpoint_policy_config_sha256=checkpoint_hash,
        )
        _write_report(options.report_path, report)
        raise ValueError(f"source_target_module_mismatch: {_format_mismatch(module_comparison)}")
    try:
        loaded = load_policy_transfer_state(
            policy,
            policy_config,
            selected_state,
            strict=options.strict,
        )
    except ValueError as error:
        report = _failure_report(
            options,
            policy,
            selected_state,
            source_sha256=source_sha256,
            target_hash=target_hash,
            config_diff=config_diff,
            comparison=module_comparison,
            failure_reason="policy_transfer_load_failure",
            checkpoint_policy_config_sha256=checkpoint_hash,
        )
        _write_report(options.report_path, report)
        raise error
    report = PolicyInitializationReport(
        source=str(options.checkpoint.resolve()),
        source_sha256=source_sha256,
        state=options.state,
        strict=options.strict,
        source_policy_config_sha256=loaded.source_policy_config_sha256,
        target_policy_config_sha256=loaded.target_policy_config_sha256,
        config_hash_match=loaded.config_hash_match,
        config_diff=config_diff,
        loaded=loaded.loaded,
        missing=loaded.missing,
        unexpected=loaded.unexpected,
        shape_mismatch=loaded.shape_mismatch,
        dtype_mismatch=loaded.dtype_mismatch,
        policy_state_sha256=loaded.policy_state_sha256,
        encoder_state_sha256=loaded.encoder_state_sha256,
        backbone_state_sha256=loaded.backbone_state_sha256,
        process_state_sha256=loaded.process_state_sha256,
        action_head_state_sha256=loaded.action_head_state_sha256,
        normalizer_state_sha256=loaded.normalizer_state_sha256,
        checkpoint_policy_config_sha256=checkpoint_hash,
    )
    _write_report(options.report_path, report)
    return report


def _selected_state(
    checkpoint: ILCheckpointPayload,
    state: Literal["online", "ema"],
) -> Mapping[str, object]:
    """Select one complete transfer state and reject absent EMA explicitly."""

    if state == "online":
        return checkpoint["policy_state"]
    ema = checkpoint.get("ema_policy_state")
    if ema is None:
        raise ValueError("policy_init.state='ema' requires checkpoint.ema_policy_state.")
    return ema


def _compare_transfer_modules(
    policy: VisuomotorPolicy,
    transfer_state: Mapping[str, object],
) -> ModuleStateComparison:
    """Parse transfer state and compare its complete module portion."""

    parsed = parse_policy_transfer_state(transfer_state, "policy_init.selected_state")
    return _module_comparison(policy, parsed["module_state"])


def _module_comparison(
    policy: VisuomotorPolicy,
    module_state: Mapping[str, object],
) -> ModuleStateComparison:
    """Compare a parsed module mapping without changing the target."""

    from dp_modified.policy.transfer import compare_module_state

    return compare_module_state(policy.state_dict(), module_state)


def _failure_report(
    options: PolicyInitializationOptions,
    policy: VisuomotorPolicy,
    transfer_state: Mapping[str, object],
    *,
    source_sha256: str,
    target_hash: str,
    config_diff: tuple[str, ...],
    comparison: ModuleStateComparison,
    failure_reason: str,
    checkpoint_policy_config_sha256: str | None,
) -> PolicyInitializationReport:
    """Build best-effort evidence before a strict load failure mutates nothing."""

    parsed = parse_policy_transfer_state(transfer_state, "policy_init.selected_state")
    current = policy.state_dict()
    return PolicyInitializationReport(
        source=str(options.checkpoint.resolve()),
        source_sha256=source_sha256,
        state=options.state,
        strict=options.strict,
        source_policy_config_sha256=parsed["policy_config_sha256"],
        target_policy_config_sha256=target_hash,
        config_hash_match=parsed["policy_config_sha256"] == target_hash,
        config_diff=config_diff,
        loaded=comparison.loaded,
        missing=comparison.missing,
        unexpected=comparison.unexpected,
        shape_mismatch=comparison.shape_mismatch,
        dtype_mismatch=comparison.dtype_mismatch,
        policy_state_sha256=hash_tensor_mapping(current),
        encoder_state_sha256=hash_tensor_mapping(_prefix_state(current, "encoder.")),
        backbone_state_sha256=hash_tensor_mapping(_prefix_state(current, "backbone.")),
        process_state_sha256=hash_tensor_mapping(_prefix_state(current, "process.")),
        action_head_state_sha256=hash_tensor_mapping(
            _prefix_state(current, "action_head.")
        ),
        normalizer_state_sha256=hash_normalizer_state(policy.normalizer.state_dict()),
        failure_reason=failure_reason,
        checkpoint_policy_config_sha256=checkpoint_policy_config_sha256,
    )


def _format_mismatch(comparison: ModuleStateComparison) -> str:
    """Format strict module mismatch evidence."""

    return (
        "policy_init module state is incompatible: "
        f"missing={list(comparison.missing)!r}, unexpected={list(comparison.unexpected)!r}, "
        f"shape_mismatch={list(comparison.shape_mismatch)!r}, "
        f"dtype_mismatch={list(comparison.dtype_mismatch)!r}."
    )


def _config_diff(source: Mapping[str, object], target: Mapping[str, object]) -> tuple[str, ...]:
    """Return deterministic dotted differences in two canonical mappings."""

    differences: list[str] = []

    def visit(left: object, right: object, path: str) -> None:
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            for key in sorted(set(left) | set(right), key=str):
                child = f"{path}.{key}" if path else str(key)
                if key not in left or key not in right:
                    differences.append(child)
                else:
                    visit(left[key], right[key], child)
            return
        if left != right:
            differences.append(path)

    visit(source, target, "")
    return tuple(differences)


def _prefix_state(state: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """Return a policy-component mapping with its prefix removed."""

    return {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}


def _write_report(path: Path | None, report: PolicyInitializationReport) -> None:
    """Atomically write an optional initialization JSON report."""

    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


__all__ = [
    "PolicyInitializationOptions",
    "PolicyInitializationReport",
    "initialize_policy_from_il",
]
