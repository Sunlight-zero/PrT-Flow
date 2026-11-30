"""Reference-SAC-only options and parser."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Mapping, Sequence

from dp_modified.rl.data.replay import ReplayBufferOptions


@dataclass(frozen=True)
class ReferenceSACOptions:
    """Actor, critic, entropy, and replay settings private to Reference SAC."""

    actor_hidden_dims: tuple[int, ...]
    critic_hidden_dims: tuple[int, ...]
    actor_learning_rate: float
    critic_learning_rate: float
    alpha_learning_rate: float
    log_std_min: float
    log_std_max: float
    gamma: float
    tau: float
    alpha_init: float
    updates_per_batch: int
    min_replay_size: int
    replay: ReplayBufferOptions
    offline_updates: int = 0


def parse_options(config: Mapping[str, object]) -> ReferenceSACOptions:
    """Parse and validate Reference-SAC-specific options.

    Args:
        config: Mapping below ``algorithm.options``.

    Returns:
        Frozen Reference SAC actor, optimizer, update, and replay options.

    Raises:
        ValueError: If a required range, sampler, storage, or shape is invalid.
    """

    allowed = {field.name for field in fields(ReferenceSACOptions)}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown reference_sac options: {sorted(unknown)}")
    replay_mapping = config.get("replay", {})
    if not isinstance(replay_mapping, Mapping):
        raise ValueError("algorithm.options.replay must be a mapping.")
    sampler = str(replay_mapping.get("sampler", "random"))
    storage = str(replay_mapping.get("storage", "tensor"))
    if sampler not in {"random", "sequence"} or storage not in {"tensor", "memmap"}:
        raise ValueError("Reference SAC replay sampler/storage is unsupported.")
    sequence_length = replay_mapping.get("sequence_length")
    replay = ReplayBufferOptions(
        capacity=_integer(replay_mapping.get("capacity", 4096)),
        batch_size=_integer(replay_mapping.get("batch_size", 64)),
        storage=storage,  # type: ignore[arg-type]
        sampler=sampler,  # type: ignore[arg-type]
        sequence_length=None if sequence_length is None else _integer(sequence_length),
    )
    options = ReferenceSACOptions(
        actor_hidden_dims=_widths(config.get("actor_hidden_dims", [256, 256]), "actor_hidden_dims"),
        critic_hidden_dims=_widths(config.get("critic_hidden_dims", [256, 256]), "critic_hidden_dims"),
        actor_learning_rate=_floating(config.get("actor_learning_rate", 3.0e-4)),
        critic_learning_rate=_floating(config.get("critic_learning_rate", 3.0e-4)),
        alpha_learning_rate=_floating(config.get("alpha_learning_rate", 3.0e-4)),
        log_std_min=_floating(config.get("log_std_min", -20.0)),
        log_std_max=_floating(config.get("log_std_max", 2.0)),
        gamma=_floating(config.get("gamma", 0.99)),
        tau=_floating(config.get("tau", 0.005)),
        alpha_init=_floating(config.get("alpha_init", 0.2)),
        updates_per_batch=_integer(config.get("updates_per_batch", 1)),
        min_replay_size=_integer(config.get("min_replay_size", replay.batch_size)),
        replay=replay,
        offline_updates=_integer(config.get("offline_updates", 0)),
    )
    if not 0.0 < options.gamma <= 1.0 or not 0.0 < options.tau <= 1.0:
        raise ValueError("Reference SAC gamma must be in (0,1] and tau in (0,1].")
    if min(options.actor_learning_rate, options.critic_learning_rate, options.alpha_learning_rate, options.alpha_init) <= 0:
        raise ValueError("Reference SAC learning rates and alpha_init must be positive.")
    if not options.log_std_min < options.log_std_max:
        raise ValueError("Reference SAC requires log_std_min < log_std_max.")
    if options.updates_per_batch <= 0 or options.min_replay_size <= 0:
        raise ValueError("Reference SAC update and replay thresholds must be positive.")
    if options.offline_updates < 0:
        raise ValueError("Reference SAC offline_updates must be non-negative.")
    return options


def _widths(value: object, name: str) -> tuple[int, ...]:
    """Validate hidden widths.

    Args:
        value: Configured sequence of positive integer widths.
        name: Option name used in validation errors.

    Returns:
        Nonempty immutable sequence of positive layer widths.
    """
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"algorithm.options.{name} must be a sequence.")
    widths = tuple(_integer(item) for item in value)
    if not widths or any(width <= 0 for width in widths):
        raise ValueError(f"algorithm.options.{name} must contain positive widths.")
    return widths


def _integer(value: object) -> int:
    """Parse an integer-compatible Reference SAC scalar."""

    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"expected an integer-compatible scalar, got {type(value).__name__}.")
    return int(value)


def _floating(value: object) -> float:
    """Parse a finite Reference SAC scalar.

    Args:
        value: Raw numeric or numeric-string option value.

    Returns:
        Finite floating-point option value.
    """

    if not isinstance(value, (str, bytes, int, float)):
        raise ValueError(f"expected a float-compatible scalar, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Reference SAC scalars must be finite.")
    return result
