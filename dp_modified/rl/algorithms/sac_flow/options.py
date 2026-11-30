"""Strict continuous SAC-Flow algorithm-owned option parsing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast
import math


SourceSequenceBoundary = Literal["episode_end", "terminated_only"]


@dataclass(frozen=True)
class SACFlowOptions:
    """Shared runtime options; raw YAML keys are validated per training mode.

    Inactive defaults support the common lifecycle's scalar contract, but are
    not user-configurable in modes that do not consume them.
    """

    training_mode: Literal["from_scratch", "offline_to_online"]
    critic_hidden_dims: tuple[int, ...]
    dataset_proportion: float
    offline_steps: int
    start_training: int
    utd_ratio: int
    buffer_size: int
    batch_size: int
    gamma: float
    tau: float
    q_agg: Literal["mean", "min"]
    offline_alpha: float
    online_alpha: float
    sac_alpha: float
    target_entropy: float
    learning_rate: float
    alpha_learning_rate: float
    offline_noise_std: float
    online_noise_std: float
    entropy_regularization: bool = True
    temperature_update_rule: Literal["entropy_target"] = "entropy_target"
    weight_decay: float = 0.0
    policy_density: Literal["source_path", "exact_action"] = "source_path"
    offline_bc_mode: Literal["velocity", "finite_step"] = "velocity"
    offline_bc_target_space: Literal["action", "terminal_preimage"] = "action"
    offline_paired_actor_objective: Literal["sac_plus_mse", "mse_only"] = "sac_plus_mse"
    online_actor_supervision: Literal["sample_action_mse", "source_flow_bc"] = "sample_action_mse"
    online_actor_start_step: int = 0
    policy_ema_decay: float | None = None
    policy_ema_start_update: int = 0
    max_additional_collection_rounds: int | None = None
    source_sequence_boundary: SourceSequenceBoundary = "episode_end"
    actor_learning_rate: float = 3.0e-4
    critic_learning_rate: float = 1.0e-3
    policy_delay: int = 3
    dataset_replace_interval: int = 1000
    critic_activation: Literal["relu", "gelu", "mish"] = "gelu"
    critic_layer_norm: bool = True
    critic_layer_norm_eps: float = 1.0e-6
    critic_gelu_approximate: Literal["none", "tanh"] = "none"
    critic_initialization: Literal["torch_default", "xavier_uniform"] = "xavier_uniform"


ParsedSACFlowOptions = SACFlowOptions
SACFlowUpdateMode = Literal["offline", "offline_online", "online"]

_TOP_LEVEL_KEYS = {
    "training_mode", "critic_hidden_dims", "dataset_proportion", "offline_steps",
    "start_training", "utd_ratio", "buffer_size", "batch_size", "gamma", "tau",
    "q_agg", "offline_alpha", "online_alpha", "sac_alpha", "target_entropy", "learning_rate",
    "alpha_learning_rate", "offline_noise_std", "online_noise_std", "weight_decay",
    "entropy_regularization", "temperature_update_rule",
    "policy_density", "policy_ema_decay", "policy_ema_start_update",
    "offline_bc_mode", "offline_bc_target_space", "offline_paired_actor_objective",
    "online_actor_supervision", "online_actor_start_step",
    "max_additional_collection_rounds",
    "source_sequence_boundary",
    "actor_learning_rate", "critic_learning_rate", "policy_delay",
    "dataset_replace_interval",
    "critic_activation", "critic_layer_norm", "critic_layer_norm_eps",
    "critic_gelu_approximate", "critic_initialization",
}

# Reject explicitly supplied fields even when their value equals a default:
# accepting an unused option makes subsequent CLI overrides misleading.
_CROSSQ_ONLY_KEYS = {"actor_learning_rate", "critic_learning_rate", "policy_delay"}
_JOINT_ONLY_KEYS = {
    "learning_rate", "weight_decay", "tau", "dataset_proportion",
    "offline_alpha", "offline_noise_std", "online_noise_std",
    "offline_bc_mode", "offline_bc_target_space", "offline_paired_actor_objective",
    "online_actor_supervision", "online_actor_start_step",
    "policy_ema_decay", "policy_ema_start_update", "dataset_replace_interval",
    "source_sequence_boundary",
    "critic_activation", "critic_layer_norm", "critic_layer_norm_eps",
    "critic_gelu_approximate", "critic_initialization",
    "temperature_update_rule",
}


def _validate_mode_keys(config: Mapping[str, object], training_mode: str) -> None:
    """Reject settings without an implementation in the selected protocol.

    Args:
        config: Explicit algorithm options after YAML composition/CLI overrides.
        training_mode: Validated training-mode discriminator.

    Returns:
        None; raises ValueError naming all inapplicable keys.
    """

    forbidden = _JOINT_ONLY_KEYS if training_mode == "from_scratch" else _CROSSQ_ONLY_KEYS
    unused = sorted(set(config) & forbidden)
    if unused:
        raise ValueError(f"SAC-Flow training_mode={training_mode!r} does not use option(s): {unused}")
    if training_mode == "from_scratch":
        if config.get("q_agg", "min") != "min":
            raise ValueError("SAC-Flow from_scratch CrossQ requires q_agg='min'.")
        if _floating(config.get("online_alpha", 0.0)) != 0.0:
            raise ValueError("SAC-Flow from_scratch has no actor MSE; online_alpha must be zero.")


def _positive_int(value: object, name: str) -> int:
    """Parse one positive integer option."""

    result = _integer(value)
    if result <= 0:
        raise ValueError(f"SAC-Flow {name} must be positive.")
    return result


def _nonnegative_float(value: object, name: str) -> float:
    """Parse one non-negative floating option."""

    result = _floating(value)
    if result < 0.0:
        raise ValueError(f"SAC-Flow {name} must be non-negative.")
    return result


def parse_options(config: Mapping[str, object]) -> SACFlowOptions:
    """Parse continuous SAC-Flow options and reject unsupported variants.

    Args:
        config: Raw SAC-Flow option mapping. ``max_additional_collection_rounds``
            optionally bounds only the collection rounds executed by this
            invocation, without shrinking replay or collector capacity. Zero
            finishes after the configured offline stage without entering online
            collection; ``None`` leaves collection bounded by its normal budget.
            ``source_sequence_boundary`` optionally selects terminated-only
            boundaries for static physical source windows; episode-safe and
            online boundaries and bootstrap masks are unchanged.
            The ``entropy_target`` temperature rule minimizes alpha * (H - target)
            on sampled-entropy actor steps.
            Explicit keys unused by the selected training mode are rejected,
            including inherited defaults. Twin-Q numerical settings are passed
            to the shared critic factory without post-construction mutation.

    Returns:
        Fully validated SAC-Flow options.
    """

    unknown = sorted(str(key) for key in set(config) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"unknown SAC-Flow algorithm option(s): {unknown}")
    critic_value = config.get("critic_hidden_dims", (512, 512, 512, 512))
    if not isinstance(critic_value, Sequence) or isinstance(critic_value, (str, bytes)):
        raise ValueError("SAC-Flow critic_hidden_dims must be a sequence.")
    critic_hidden_dims = tuple(int(value) for value in critic_value)
    if not critic_hidden_dims or any(value <= 0 for value in critic_hidden_dims):
        raise ValueError("SAC-Flow critic_hidden_dims must contain positive widths.")
    training_mode = str(config.get("training_mode", "offline_to_online"))
    if training_mode not in {"from_scratch", "offline_to_online"}:
        raise ValueError("SAC-Flow training_mode must be from_scratch or offline_to_online.")
    _validate_mode_keys(config, training_mode)
    density = config.get("policy_density", "source_path")
    if density not in {"source_path", "exact_action"}:
        raise ValueError("SAC-Flow policy_density must be source_path or exact_action.")
    # CrossQ exact actors sample only their base distribution. These joint-
    # learner noise fields remain forbidden as explicit from-scratch options.
    exact_from_scratch = training_mode == "from_scratch" and density == "exact_action"
    q_agg = str(config.get("q_agg", "min" if training_mode == "from_scratch" else "mean"))
    if q_agg not in {"mean", "min"}:
        raise ValueError("SAC-Flow q_agg must be 'mean' or 'min'.")
    activation = config.get("critic_activation", "gelu")
    initialization = config.get("critic_initialization", "xavier_uniform")
    approximation = config.get("critic_gelu_approximate", "none")
    if activation not in {"relu", "gelu", "mish"}:
        raise ValueError("SAC-Flow critic_activation must be relu, gelu, or mish.")
    if initialization not in {"torch_default", "xavier_uniform"}:
        raise ValueError("SAC-Flow critic_initialization must be torch_default or xavier_uniform.")
    if approximation not in {"none", "tanh"}:
        raise ValueError("SAC-Flow critic_gelu_approximate must be none or tanh.")
    layer_norm = _boolean(config.get("critic_layer_norm", True), "critic_layer_norm")
    layer_norm_eps = _floating(config.get("critic_layer_norm_eps", 1.0e-6))
    if layer_norm_eps <= 0:
        raise ValueError("SAC-Flow critic_layer_norm_eps must be positive.")
    if not layer_norm and "critic_layer_norm_eps" in config:
        raise ValueError("critic_layer_norm_eps requires critic_layer_norm=true.")
    if activation != "gelu" and "critic_gelu_approximate" in config:
        raise ValueError("critic_gelu_approximate requires critic_activation='gelu'.")
    online_alpha = _floating(config.get("online_alpha", 0.0 if training_mode == "from_scratch" else 100.0))
    source_sequence_boundary = config.get("source_sequence_boundary", "episode_end")
    if source_sequence_boundary not in {"episode_end", "terminated_only"}:
        raise ValueError("SAC-Flow source_sequence_boundary must be episode_end or terminated_only.")
    if config.get("temperature_update_rule", "entropy_target") != "entropy_target":
        raise ValueError("SAC-Flow temperature_update_rule must be entropy_target.")
    options = SACFlowOptions(
        training_mode=cast(Literal["from_scratch", "offline_to_online"], training_mode),
        critic_hidden_dims=critic_hidden_dims,
        dataset_proportion=_floating(config.get("dataset_proportion", 1.0)),
        offline_steps=_integer(config.get("offline_steps", 1_000_000 if training_mode == "offline_to_online" else 0)),
        start_training=_integer(config.get("start_training", 5_000)),
        utd_ratio=_positive_int(config.get("utd_ratio", 1), "utd_ratio"),
        buffer_size=_positive_int(config.get("buffer_size", 2_000_000), "buffer_size"),
        batch_size=_positive_int(config.get("batch_size", 256), "batch_size"),
        gamma=_floating(config.get("gamma", 0.99)),
        tau=_floating(config.get("tau", 0.005)),
        q_agg=cast(Literal["mean", "min"], q_agg),
        offline_alpha=_floating(config.get("offline_alpha", online_alpha)),
        online_alpha=online_alpha,
        sac_alpha=_floating(config.get("sac_alpha", 0.2)),
        target_entropy=_floating(config.get("target_entropy", 0.0)),
        learning_rate=_floating(config.get("learning_rate", 3.0e-4)),
        alpha_learning_rate=_floating(config.get("alpha_learning_rate", 3.0e-4)),
        offline_noise_std=_nonnegative_float(config.get("offline_noise_std", 0.0 if exact_from_scratch else 0.1), "offline_noise_std"),
        online_noise_std=_nonnegative_float(config.get("online_noise_std", 0.0 if exact_from_scratch else 0.05), "online_noise_std"),
        entropy_regularization=_boolean(
            config.get("entropy_regularization", True), "entropy_regularization"
        ),
        weight_decay=_nonnegative_float(config.get("weight_decay", 0.0), "weight_decay"),
        source_sequence_boundary=cast(SourceSequenceBoundary, source_sequence_boundary),
        actor_learning_rate=_floating(config.get("actor_learning_rate", 3.0e-4)),
        critic_learning_rate=_floating(config.get("critic_learning_rate", 1.0e-3)),
        policy_delay=_positive_int(config.get("policy_delay", 3), "policy_delay"),
        dataset_replace_interval=_positive_int(config.get("dataset_replace_interval", 1000), "dataset_replace_interval"),
        critic_activation=cast(Literal["relu", "gelu", "mish"], activation),
        critic_layer_norm=layer_norm,
        critic_layer_norm_eps=layer_norm_eps,
        critic_gelu_approximate=cast(Literal["none", "tanh"], approximation),
        critic_initialization=cast(Literal["torch_default", "xavier_uniform"], initialization),
    )
    options = replace(options, policy_density=cast(Literal["source_path", "exact_action"], density))
    offline_bc_mode = config.get("offline_bc_mode", "velocity")
    if offline_bc_mode not in {"velocity", "finite_step"}:
        raise ValueError("SAC-Flow offline_bc_mode must be velocity or finite_step.")
    options = replace(
        options,
        offline_bc_mode=cast(Literal["velocity", "finite_step"], offline_bc_mode),
    )
    target_space = config.get("offline_bc_target_space", "action")
    if target_space not in {"action", "terminal_preimage"}:
        raise ValueError(
            "SAC-Flow offline_bc_target_space must be action or terminal_preimage; "
            "implicit mode-dependent coordinates are not supported."
        )
    options = replace(
        options,
        offline_bc_target_space=cast(
            Literal["action", "terminal_preimage"], target_space
        ),
    )
    offline_paired_actor_objective = config.get(
        "offline_paired_actor_objective", "sac_plus_mse"
    )
    if offline_paired_actor_objective not in {"sac_plus_mse", "mse_only"}:
        raise ValueError(
            "SAC-Flow offline_paired_actor_objective must be sac_plus_mse or mse_only."
        )
    options = replace(
        options,
        offline_paired_actor_objective=cast(
            Literal["sac_plus_mse", "mse_only"], offline_paired_actor_objective
        ),
    )
    online_actor_supervision = config.get("online_actor_supervision", "sample_action_mse")
    if online_actor_supervision not in {"sample_action_mse", "source_flow_bc"}:
        raise ValueError(
            "SAC-Flow online_actor_supervision must be sample_action_mse or source_flow_bc."
        )
    online_actor_start_step = _integer(config.get("online_actor_start_step", 0))
    if online_actor_start_step < 0:
        raise ValueError("SAC-Flow online_actor_start_step must be non-negative.")
    options = replace(
        options,
        online_actor_supervision=cast(
            Literal["sample_action_mse", "source_flow_bc"], online_actor_supervision
        ),
        online_actor_start_step=online_actor_start_step,
    )
    ema_decay = config.get("policy_ema_decay")
    if ema_decay is not None:
        ema_decay = _floating(ema_decay)
        if not 0.0 < ema_decay < 1.0:
            raise ValueError("SAC-Flow policy_ema_decay must be in (0,1) or null.")
    ema_start = _integer(config.get("policy_ema_start_update", 0))
    if ema_start < 0:
        raise ValueError("SAC-Flow policy_ema_start_update must be non-negative.")
    if ema_decay is None and ema_start != 0:
        raise ValueError("SAC-Flow policy_ema_start_update requires policy_ema_decay.")
    options = replace(
        options,
        policy_ema_decay=ema_decay,
        policy_ema_start_update=ema_start,
    )
    max_rounds = config.get("max_additional_collection_rounds")
    if max_rounds is not None and (
        not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or max_rounds < 0
    ):
        raise ValueError("SAC-Flow max_additional_collection_rounds must be a non-negative integer or null.")
    options = replace(
        options,
        max_additional_collection_rounds=max_rounds,
    )
    if options.policy_density == "exact_action" and (options.offline_noise_std or options.online_noise_std):
        raise ValueError("exact_action uses only the base noise; transition noise must be zero.")
    if options.offline_bc_mode == "finite_step" and options.policy_density != "exact_action":
        raise ValueError("finite_step offline BC requires policy_density='exact_action'.")
    if options.offline_bc_target_space == "terminal_preimage" and options.policy_density != "exact_action":
        raise ValueError("terminal_preimage offline BC requires policy_density='exact_action'.")
    if options.online_actor_supervision == "source_flow_bc" and options.training_mode != "offline_to_online":
        raise ValueError("source_flow_bc online supervision requires training_mode='offline_to_online'.")
    if not options.entropy_regularization and options.policy_density != "exact_action":
        raise ValueError(
            "entropy_regularization=false currently requires policy_density='exact_action' so "
            "omitting density does not change transition-noise sampling."
        )
    if not 0.0 < options.dataset_proportion <= 1.0:
        raise ValueError("SAC-Flow dataset_proportion must be in (0,1].")
    if options.offline_steps < 0 or options.start_training < 0:
        raise ValueError("SAC-Flow offline_steps and start_training must be non-negative.")
    if options.training_mode != "offline_to_online" and options.offline_steps != 0:
        raise ValueError("SAC-Flow from_scratch requires offline_steps=0.")
    if (options.training_mode == "from_scratch" and options.policy_density == "exact_action"
            and not options.entropy_regularization):
        raise ValueError("from_scratch requires entropy_regularization=true.")
    if options.training_mode == "from_scratch" and (
        options.online_actor_start_step != 0 or options.policy_ema_decay is not None
    ):
        raise ValueError("from_scratch uses its own policy_delay; actor warmup and policy EMA are unsupported.")
    if options.actor_learning_rate <= 0.0 or options.critic_learning_rate <= 0.0:
        raise ValueError("SAC-Flow actor/critic learning rates must be positive.")
    if not 0.0 < options.gamma <= 1.0 or not 0.0 < options.tau <= 1.0:
        raise ValueError("SAC-Flow gamma must be in (0,1] and tau in (0,1].")
    if options.offline_alpha < 0.0 or options.online_alpha < 0.0 or options.sac_alpha <= 0.0:
        raise ValueError(
            "SAC-Flow offline_alpha and online_alpha must be non-negative and sac_alpha positive."
        )
    if options.learning_rate <= 0.0 or options.alpha_learning_rate <= 0.0:
        raise ValueError("SAC-Flow learning rates must be positive.")
    return options


def _integer(value: object) -> int:
    """Parse an integer-compatible algorithm scalar."""

    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"expected an integer-compatible scalar, got {type(value).__name__}.")
    return int(value)


def _floating(value: object) -> float:
    """Parse a float-compatible algorithm scalar."""

    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"expected a float-compatible scalar, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("SAC-Flow scalar options must be finite.")
    return result


def _boolean(value: object, name: str) -> bool:
    """Parse one strict boolean algorithm option.

    Args:
        value: Raw configuration value; integers and strings are rejected.
        name: Option label included in validation errors.

    Returns:
        The validated Python boolean.

    Raises:
        ValueError: If ``value`` is not a Python boolean.
    """

    if not isinstance(value, bool):
        raise ValueError(f"SAC-Flow {name} must be boolean.")
    return value


__all__ = ["ParsedSACFlowOptions", "SACFlowOptions", "SACFlowUpdateMode", "parse_options"]
