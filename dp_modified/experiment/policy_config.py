"""Canonical policy configuration shared by IL and RL composition roots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from dp_modified.core.config_values import config_int
from dp_modified.core.horizon import Horizon
from dp_modified.core.policy_artifacts import canonical_config_sha256


@dataclass(frozen=True)
class PolicyBuildConfig:
    """Validated future-action horizon and canonical model component mappings."""

    horizon: Horizon
    encoder: Mapping[str, object]
    backbone: Mapping[str, object]
    process: Mapping[str, object]


def parse_policy_build_config(
    config: Mapping[str, object], *, required: bool = True
) -> PolicyBuildConfig | None:
    """Parse the one canonical ``horizon``/``model`` policy mapping.

    Args:
        config: Resolved configuration containing the policy-owned sections.
        required: If true, both sections and all three model components are
            mandatory. Direct actors may pass false to use an independent
            action horizon without a generative model configuration.

    Returns:
        A validated generative policy configuration, or ``None`` for a direct
        actor without a model when ``required`` is false. Its optional horizon
        is validated separately and remains available to composition.

    Raises:
        ValueError: If a required section, horizon field, or model component is
            absent or malformed.
    """

    has_model = "model" in config
    has_horizon = "horizon" in config
    if not has_model and not has_horizon:
        if required:
            raise ValueError("shared policy construction requires both model and horizon sections.")
        return None
    if has_horizon and not has_model and not required:
        parse_action_horizon(config)
        return None
    if not has_model or not has_horizon:
        raise ValueError("shared policy construction requires both model and horizon sections.")
    horizon_value = config.get("horizon")
    model_value = config.get("model")
    if not isinstance(horizon_value, Mapping) or not isinstance(model_value, Mapping):
        raise ValueError("horizon and model sections must be mappings.")
    if horizon_value.get("action_alignment") != "future":
        raise ValueError("horizon.action_alignment must be 'future'.")
    horizon = Horizon(
        obs_steps=config_int(horizon_value.get("obs_steps"), name="horizon.obs_steps"),
        pred_steps=config_int(horizon_value.get("pred_steps"), name="horizon.pred_steps"),
        action_steps=config_int(horizon_value.get("action_steps"), name="horizon.action_steps"),
        latency_steps=config_int(horizon_value.get("latency_steps"), name="horizon.latency_steps"),
        action_alignment="future",
    )
    sections: dict[str, Mapping[str, object]] = {}
    for name in ("encoder", "backbone", "process"):
        value = model_value.get(name)
        if not isinstance(value, Mapping):
            raise ValueError(f"model.{name} must be a mapping for shared policy construction.")
        sections[name] = dict(value)
    if model_value.get("action_head") is not None:
        raise ValueError("model.action_head is unsupported in this release.")
    return PolicyBuildConfig(
        horizon=horizon,
        encoder=sections["encoder"],
        backbone=sections["backbone"],
        process=sections["process"],
    )


def parse_action_horizon(config: Mapping[str, object]) -> Horizon:
    """Parse an actor's horizon independently of a generative model.

    Args:
        config: Resolved configuration with optional canonical ``horizon``.

    Returns:
        Validated future-action horizon, defaulting to single-step control.
    """
    value = config.get("horizon")
    if value is None:
        return Horizon(1, 1, 1, 0, "future")
    if not isinstance(value, Mapping) or value.get("action_alignment") != "future":
        raise ValueError("horizon must declare future action alignment")
    return Horizon(
        obs_steps=config_int(value.get("obs_steps"), name="horizon.obs_steps"),
        pred_steps=config_int(value.get("pred_steps"), name="horizon.pred_steps"),
        action_steps=config_int(value.get("action_steps"), name="horizon.action_steps"),
        latency_steps=config_int(value.get("latency_steps"), name="horizon.latency_steps"),
        action_alignment="future",
    )


def policy_config_mapping(policy_config: PolicyBuildConfig) -> dict[str, object]:
    """Return the canonical hashable mapping without task or runtime fields."""

    horizon = policy_config.horizon
    model: dict[str, object] = {
        "encoder": dict(policy_config.encoder),
        "backbone": dict(policy_config.backbone),
        "process": dict(policy_config.process),
    }
    return {
        "horizon": {
            "obs_steps": horizon.obs_steps,
            "pred_steps": horizon.pred_steps,
            "action_steps": horizon.action_steps,
            "latency_steps": horizon.latency_steps,
            "action_alignment": horizon.action_alignment,
        },
        "model": model,
    }


def policy_config_sha256(policy_config: PolicyBuildConfig) -> str:
    """Hash the model contract while excluding its optional execution strategy.

    Args:
        policy_config: Complete canonical policy configuration. Its full mapping
            remains available for resolved-config and provenance reporting.

    Returns:
        SHA-256 of the parameter/process contract. The Transformer backbone's
        ``forward_execution`` field is omitted because it preserves weights
        and finite maps. Head and layer geometry remain hashed.
    """

    semantic_config = policy_config
    if policy_config.backbone.get("type") == "orthogonal_causal_transformer":
        semantic_config = replace(
            policy_config,
            backbone={key: value for key, value in policy_config.backbone.items() if key != "forward_execution"},
        )
    return canonical_config_sha256(policy_config_mapping(semantic_config))


__all__ = [
    "PolicyBuildConfig",
    "parse_policy_build_config",
    "policy_config_mapping",
    "policy_config_sha256",
]
