"""Strict factory for task-neutral critic variants."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, cast
import math

from dp_modified.rl.critics.base import (
    ConditionFieldSpec,
    CriticVariant,
    FlattenConditionFeatures,
)
from dp_modified.rl.critics.mlp import SingleQMLPCritic, TwinQMLPCritic
from dp_modified.rl.critics.crossq import CrossQFlowCritic


CriticType = Literal["twin_q_mlp", "single_q_mlp", "crossq"]
_COMMON_KEYS = {"type", "hidden_dims", "activation", "layer_norm", "initialization"}


def build_critic(
    config: Mapping[str, object],
    *,
    condition_spec: tuple[ConditionFieldSpec, ...],
    action_steps: int,
    action_dim: int,
    kind: Literal["state", "action"] | None = None,
) -> CriticVariant:
    """Build one strict critic variant from a condition spec and action shape.

    Args:
        config: Mapping with a finite critic schema and ``type``.
            Q MLPs accept positive ``layer_norm_eps`` when LayerNorm is
            enabled and ``gelu_approximate`` (none/tanh) for GELU activations.
            ``crossq`` accepts only type/hidden_dims; its ReLU, BatchRenorm,
            and torch initialization are fixed by that topology.
        condition_spec: Ordered condition fields consumed by the adapter.
        action_steps: Action horizon ``Ta``.
        action_dim: Per-step action width ``Da``.
        kind: Optional expected state/action kind for early mismatch errors.

    Returns:
        An action-value critic.
    """

    if not isinstance(config, Mapping):
        raise ValueError("critic config must be a mapping.")
    critic_type = config.get("type")
    if critic_type not in {"twin_q_mlp", "single_q_mlp", "crossq"}:
        raise ValueError(f"unknown critic type {critic_type!r}.")
    if kind is not None and kind != "action":
        raise ValueError(f"critic type {critic_type!r} requires kind=action.")
    allowed = _COMMON_KEYS | {"layer_norm_eps", "gelu_approximate"}
    if critic_type == "crossq":
        allowed = {"type", "hidden_dims"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"unknown critic config keys: {sorted(unknown)}")
    hidden_raw = config.get("hidden_dims", (256, 256, 256))
    if not isinstance(hidden_raw, Sequence) or isinstance(hidden_raw, (str, bytes)):
        raise ValueError("critic.hidden_dims must be a non-empty sequence of integers.")
    hidden_dims = tuple(hidden_raw)
    if not hidden_dims or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in hidden_dims):
        raise ValueError("critic.hidden_dims must contain only positive integers.")
    if critic_type == "crossq":
        if len(condition_spec) != 1 or condition_spec[0].name != "global_cond" or len(condition_spec[0].shape) != 1:
            raise ValueError("CrossQ requires one flat global_cond field.")
        if action_steps != 1 or action_dim <= 0 or condition_spec[0].shape[0] <= 0:
            raise ValueError("CrossQ requires action_steps=1 and positive action/observation widths.")
        return CrossQFlowCritic(condition_spec[0].shape[0], action_dim, hidden_dims)
    activation = config.get("activation", "gelu")
    initialization = config.get("initialization", "torch_default")
    layer_norm = config.get("layer_norm", False)
    if activation not in {"relu", "gelu", "mish"} or initialization not in {"torch_default", "xavier_uniform"}:
        raise ValueError("critic activation or initialization is unsupported.")
    if not isinstance(layer_norm, bool):
        raise ValueError("critic.layer_norm must be bool.")
    eps = config.get("layer_norm_eps", 1.0e-5)
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("critic.layer_norm_eps must be finite and positive.")
    approximation = config.get("gelu_approximate", "none")
    if approximation not in {"none", "tanh"}:
        raise ValueError("critic.gelu_approximate must be none or tanh.")
    if "layer_norm_eps" in config and not layer_norm:
        raise ValueError("critic.layer_norm_eps requires layer_norm=true.")
    if "gelu_approximate" in config and activation != "gelu":
        raise ValueError("critic.gelu_approximate requires activation='gelu'.")
    adapter = FlattenConditionFeatures(condition_spec)
    activation_name = cast(Literal["relu", "gelu", "mish"], activation)
    initialization_name = cast(Literal["torch_default", "xavier_uniform"], initialization)
    if critic_type == "twin_q_mlp":
        return TwinQMLPCritic(
            adapter,
            action_steps=action_steps,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            activation=activation_name,
            layer_norm=layer_norm,
            initialization=initialization_name,
            layer_norm_eps=float(eps),
            gelu_approximate=cast(Literal["none", "tanh"], approximation),
        )

    return SingleQMLPCritic(
        adapter,
        action_steps=action_steps,
        action_dim=action_dim,
        hidden_dims=hidden_dims,
        activation=activation_name,
        layer_norm=layer_norm,
        initialization=initialization_name,
        layer_norm_eps=float(eps),
        gelu_approximate=cast(Literal["none", "tanh"], approximation),
    )


__all__ = ["CriticType", "build_critic"]
