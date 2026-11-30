"""Single strict parser for diagnostic selections, cadence and publication budgets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from typing import Literal, cast

from dp_modified.diagnostics.types import DiagnosticOptions, DiagnosticThresholds, Family

LiteralPreset = Literal["basic_v1", "off"]


def diagnostic_mapping(value: object, name: str) -> Mapping[str, object]:
    """Validate raw value as string-keyed mapping; return typed raw config boundary."""
    if value is None:
        return {}
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a mapping with string keys")
    return cast(Mapping[str, object], value)


def _budget(value: object, name: str) -> int:
    """Parse nonnegative integer value for name; reject booleans; return integer."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _keys(config: Mapping[str, object], allowed: set[str], name: str) -> None:
    """Reject unknown config keys outside allowed for name; return None."""
    if set(config) - allowed:
        raise ValueError(f"unknown {name} options: {sorted(set(config) - allowed)}")


def parse_diagnostic_options(value: object = None) -> DiagnosticOptions:
    """Parse evaluation.diagnostics into strict finite family selection.

    Args: value: Raw optional YAML section. Omitted defaults to basic_v1.
    Returns: Validated rollout options; no RNG/simulator/model access.
    """
    config = diagnostic_mapping(value, "evaluation.diagnostics")
    _keys(config, {"preset", "families", "trace_episodes", "max_trace_steps"}, "evaluation.diagnostics")
    preset = config.get("preset", "basic_v1")
    # YAML 1.1 maps the public unquoted `off` spelling to False at the raw boundary.
    if preset is False:
        preset = "off"
    if not isinstance(preset, str) or preset not in {"basic_v1", "off"}:
        raise ValueError("unknown diagnostics preset")
    families = config.get("families", ())
    if not isinstance(families, (list, tuple)) or any(not isinstance(family, str) for family in families):
        raise ValueError("unknown diagnostics families")
    return DiagnosticOptions(cast("LiteralPreset", preset), cast(tuple[Family, ...], tuple(families)), _budget(config.get("trace_episodes", 2), "trace_episodes"), _budget(config.get("max_trace_steps", 500), "max_trace_steps"))


def validate_checkpoint_probes_disabled(config: Mapping[str, object]) -> None:
    """Validate the disabled checkpoint probe settings in a training config."""

    trainer = diagnostic_mapping(config.get("trainer"), "trainer")
    options = diagnostic_mapping(trainer.get("diagnostics"), "trainer.diagnostics")
    _keys(options, {"checkpoint_every", "panel_size", "panel_seed"}, "trainer.diagnostics")
    if _budget(options.get("checkpoint_every", 0), "checkpoint_every") != 0:
        raise ValueError("trainer.diagnostics.checkpoint_every must be zero in this release.")


@dataclass(frozen=True)
class PublicationOptions:
    """Bounded optional W&B table and evidence uploads; local retention is independent."""

    table_rows: int = 20
    upload_artifacts: bool = False
    max_upload_bytes: int = 20971520


def parse_publication_options(value: object = None) -> PublicationOptions:
    """Parse optional logging.diagnostics; return typed table/upload budgets."""
    config = diagnostic_mapping(value, "logging.diagnostics")
    _keys(config, {"table_rows", "upload_artifacts", "max_upload_bytes"}, "logging.diagnostics")
    upload = config.get("upload_artifacts", False)
    if not isinstance(upload, bool):
        raise ValueError("upload_artifacts must be bool")
    return PublicationOptions(_budget(config.get("table_rows", 20), "table_rows"), upload, _budget(config.get("max_upload_bytes", 20971520), "max_upload_bytes"))


def parse_diagnostic_thresholds(value: object = None) -> DiagnosticThresholds:
    """Parse task-owned finite positive thresholds and cosine [-1,1].

    Args: value: Optional task.options.diagnostic_thresholds mapping.
    Returns: Frozen units-explicit thresholds; no model or reward modifications.
    """
    config = diagnostic_mapping(value, "task.diagnostic_thresholds")
    _keys(config, {field.name for field in fields(DiagnosticThresholds)}, "task.diagnostic_thresholds")
    parsed: dict[str, float] = {}
    for key, item in config.items():
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"diagnostic threshold {key} must be finite numeric")
        numeric = float(item)
        if (key == "action_reversal_cosine" and not -1 <= numeric <= 1) or (key != "action_reversal_cosine" and numeric <= 0) or (key == "action_saturation_bound_fraction" and numeric >= .5):
            raise ValueError(f"diagnostic threshold {key} outside valid range")
        parsed[key] = numeric
    return DiagnosticThresholds(**parsed)
