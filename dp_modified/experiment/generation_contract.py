"""Immutable generation-contract checks shared by evaluation tools."""

from __future__ import annotations

from collections.abc import Mapping

_RUNTIME_OVERRIDE_PATHS: tuple[tuple[str, ...], ...] = (
    ("trainer", "device"),
    ("task", "options", "cache_in_memory"),
    ("evaluation",),
    ("logging",),
)
_LEGACY_RQS_BACKBONE_TYPE = "orthogonal_causal_rqs_transformer"
_LEGACY_RQS_FIELD_MAP: tuple[tuple[str, str], ...] = (
    ("spline_bins", "bins"),
    ("spline_tail_bound", "tail_bound"),
    ("spline_min_bin_width", "min_bin_width"),
    ("spline_min_bin_height", "min_bin_height"),
    ("spline_min_derivative", "min_derivative"),
    ("spline_max_log_derivative", "max_log_derivative"),
)


def generation_contract(config: Mapping[str, object]) -> dict[str, object]:
    """Extract one canonical immutable policy-generation configuration.

    Args:
        config: Resolved run or checkpoint configuration containing complete
            horizon, task, and model sections.

    Returns:
        A detached mapping excluding only device, dataset cache, evaluation,
        and logging fields that cannot change generated policy semantics.

    Raises:
        ValueError: If keys or required sections are invalid, or the one
            supported historical RQS schema cannot be canonicalized safely.
    """

    contract = _copy_contract(config)
    if not isinstance(contract, dict):
        raise ValueError("Resolved generation config must be a mapping.")
    canonical = _canonicalize_legacy_rqs_contract(contract)
    required_sections = ("horizon", "task", "model")
    missing = [section for section in required_sections if section not in canonical]
    if missing:
        raise ValueError(
            "Resolved generation config is missing required section(s): "
            f"{', '.join(missing)}."
        )
    return canonical


def contract_difference_paths(
    left: object,
    right: object,
    path: tuple[str, ...] = (),
) -> list[str]:
    """Return stable dotted paths at which two contracts differ.

    Args:
        left: First canonical contract value.
        right: Second canonical contract value.
        path: Internal recursion path; callers normally omit it.

    Returns:
        Difference paths including missing fields and list-length changes.
    """

    label = ".".join(path) or "<root>"
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        differences: list[str] = []
        keys = sorted(set(left) | set(right))
        for key in keys:
            child_path = path + (str(key),)
            if key not in left or key not in right:
                differences.append(".".join(child_path))
                continue
            differences.extend(contract_difference_paths(left[key], right[key], child_path))
        return differences
    if isinstance(left, list) and isinstance(right, list):
        differences = []
        if len(left) != len(right):
            differences.append(f"{label} (length)")
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            differences.extend(
                contract_difference_paths(left_item, right_item, path + (str(index),))
            )
        return differences
    if left != right:
        return [label]
    return []


def validate_generation_contract(
    checkpoint_config: object,
    run_config: Mapping[str, object],
) -> None:
    """Reject checkpoint and run configs with distinct generation semantics.

    Args:
        checkpoint_config: Resolved config deserialized from a checkpoint.
        run_config: Resolved config loaded from its source run directory.

    Returns:
        ``None`` when the canonical immutable contracts agree.

    Raises:
        ValueError: If either contract is invalid or any immutable field
            differs. The error includes the first differing paths.
    """

    if not isinstance(checkpoint_config, Mapping):
        raise ValueError(
            "Checkpoint is missing its resolved config mapping; refusing to compare or load it."
        )
    checkpoint_contract = generation_contract(checkpoint_config)
    run_contract = generation_contract(run_config)
    differences = contract_difference_paths(checkpoint_contract, run_contract)
    if differences:
        preview = ", ".join(differences[:12])
        suffix = " ..." if len(differences) > 12 else ""
        raise ValueError(
            "Checkpoint/run immutable generation contract mismatch; refusing to load checkpoint. "
            f"Differing fields: {preview}{suffix}."
        )


def _copy_contract(value: object, path: tuple[str, ...] = ()) -> object:
    """Copy config values while excluding explicitly runtime-only paths."""

    if isinstance(value, Mapping):
        copied: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Configuration keys must be strings, got {type(key).__name__}.")
            child_path = path + (key,)
            if any(child_path[: len(ignored)] == ignored for ignored in _RUNTIME_OVERRIDE_PATHS):
                continue
            copied[key] = _copy_contract(item, child_path)
        return copied
    if isinstance(value, (list, tuple)):
        return [_copy_contract(item, path) for item in value]
    return value


def _canonicalize_legacy_rqs_contract(contract: dict[str, object]) -> dict[str, object]:
    """Canonicalize the supported historical RQS backbone representation."""

    model = contract.get("model")
    if not isinstance(model, Mapping):
        return contract
    backbone = model.get("backbone")
    if not isinstance(backbone, Mapping) or backbone.get("type") != _LEGACY_RQS_BACKBONE_TYPE:
        return contract
    if "scalar_map" in backbone:
        raise ValueError(
            "Legacy RQS backbone cannot contain both type=orthogonal_causal_rqs_transformer "
            "and a scalar_map section."
        )
    missing = [legacy for legacy, _ in _LEGACY_RQS_FIELD_MAP if legacy not in backbone]
    if missing:
        raise ValueError(
            "Legacy RQS backbone is missing required spline field(s): "
            f"{', '.join(missing)}."
        )
    scalar_map: dict[str, object] = {"type": "rqs"}
    canonical_backbone = dict(backbone)
    canonical_backbone["type"] = "orthogonal_causal_transformer"
    for legacy_name, canonical_name in _LEGACY_RQS_FIELD_MAP:
        scalar_map[canonical_name] = backbone[legacy_name]
        del canonical_backbone[legacy_name]
    canonical_backbone["scalar_map"] = scalar_map
    canonical_model = dict(model)
    canonical_model["backbone"] = canonical_backbone
    canonical_contract = dict(contract)
    canonical_contract["model"] = canonical_model
    return canonical_contract
