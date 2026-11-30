"""Typed values and canonical transition validation for the RL data plane."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast
from dataclasses import dataclass, field
import torch
from tensordict import TensorDictBase

from dp_modified.core.types import MetricValue
from dp_modified.diagnostics.types import DiagnosticReport


@dataclass(frozen=True)
class RLProgress:
    """Shared committed progress with a single cadence coordinate.

    ``run_steps`` is the algorithm-reported absolute coordinate used by
    logging, evaluation, and checkpoint cadence. ``env_steps``,
    ``update_steps``, and ``collected_batches`` are cumulative counts. The
    ``update_steps`` counts committed optimizer events; rolled-back PPO probe
    actor/IL steps are excluded and reported separately. ``learner_updates`` counts
    completed learner update units: a joint minibatch counts once, separately
    invoked critic and actor updates count separately.
    ``decision_transitions`` counts consumed decision-kind rows only; primitive
    collectors do not claim inferred policy replans. ``collection_rounds`` counts
    fully consumed nonempty receipts; legacy ``collected_batches`` retains its
    algorithm-owned cadence meaning. Stage fields remain descriptive.
    """

    run_steps: int
    env_steps: int
    update_steps: int
    collected_batches: int
    stage: str
    stage_steps: int
    learner_updates: int = 0
    decision_transitions: int = 0
    collection_rounds: int = 0


@dataclass
class RLUpdateResult:
    """Metrics and completed update-unit count from one learner call.

    ``learner_steps`` counts successful learner update units, independently
    of committed ``optimizer_steps``. Joint minibatches count once, separate
    actor/critic calls count separately; metrics never control either counter.
    Algorithms report the optimizer calls retained in their state; PPO probe
    rollback excludes rejected actor/IL calls, preserving its resume semantics.
    Missing measurements are omitted from ``metrics``, never replaced by zero.
    """

    metrics: Mapping[str, MetricValue] = field(default_factory=dict)
    optimizer_steps: int = 1
    learner_steps: int = 1
    diagnostics: DiagnosticReport | None = None


def transition_done(tensordict: TensorDictBase) -> torch.Tensor:
    """Compute ``next.done`` as the OR of termination and truncation flags.

    Args:
        tensordict: Batched canonical transition with boolean terminal fields
            shaped ``(..., 1)``.

    Returns:
        Boolean tensor shaped ``(..., 1)``.
    """

    terminated = tensordict.get(("next", "terminated"))
    truncated = tensordict.get(("next", "truncated"))
    for name, value in (("terminated", terminated), ("truncated", truncated)):
        if value.dtype is not torch.bool or value.ndim == 0 or value.shape[-1] != 1:
            raise ValueError(f"next.{name} must be bool with shape (..., 1), got {value.dtype} {tuple(value.shape)}")
    return cast(torch.Tensor, terminated | truncated)


def _leaf_keys(tensordict: TensorDictBase, prefix: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Return leaf keys below a canonical nested prefix."""

    return [
        key
        for key in tensordict.keys(include_nested=True, leaves_only=True)
        if isinstance(key, tuple) and key[: len(prefix)] == prefix
    ]


def _validate_observation_tree(tensordict: TensorDictBase, prefix: tuple[str, ...], batch: int) -> None:
    """Validate task-defined observation leaves without assuming a field name."""

    keys = _leaf_keys(tensordict, prefix)
    if not keys:
        raise ValueError(f"transition is missing observation leaves below {'.'.join(prefix)!r}.")
    for key in keys:
        value = tensordict.get(key)
        if not isinstance(value, torch.Tensor) or value.dtype is not torch.float32:
            raise ValueError(f"{'.'.join(key)} must be a float32 tensor, got {type(value).__name__} {getattr(value, 'dtype', None)}")
        if value.ndim < 2 or value.shape[0] != batch:
            raise ValueError(f"{'.'.join(key)} must be batch-aligned with shape (B,...), got {tuple(value.shape)}")


def validate_transition_contract(tensordict: TensorDictBase) -> None:
    """Validate a batched canonical transition using its observation tree.

    Args:
        tensordict: TensorDict with batch size ``(B,)`` and task-defined
            ``observation.<field>`` and ``next.observation.<field>`` leaves.
            Actions/rewards are float32, terminal flags are bool, and
            ``collector.trajectory_id``/``step_in_trajectory`` are integers.

    Returns:
        ``None`` when all required fields and shapes are valid.

    Raises:
        ValueError: If a required key, dtype, batch shape, or done relation is
            invalid.
    """

    if len(tensordict.batch_size) != 1:
        raise ValueError(f"canonical transitions require batch_size=(B,), got {tensordict.batch_size}.")
    batch = int(tensordict.batch_size[0])
    _validate_observation_tree(tensordict, ("observation",), batch)
    _validate_observation_tree(tensordict, ("next", "observation"), batch)

    action = tensordict.get("action", None)
    reward = tensordict.get(("next", "reward"), None)
    if not isinstance(action, torch.Tensor) or action.dtype is not torch.float32 or action.ndim < 2 or action.shape[0] != batch:
        raise ValueError(f"action must be float32 with shape (B,...), got {getattr(action, 'dtype', None)} {getattr(action, 'shape', None)}")
    if not isinstance(reward, torch.Tensor) or reward.dtype is not torch.float32 or tuple(reward.shape) != (batch, 1):
        raise ValueError(f"next.reward must be float32 with shape (B,1), got {getattr(reward, 'dtype', None)} {getattr(reward, 'shape', None)}")

    done = transition_done(tensordict)
    stored_done = tensordict.get(("next", "done"), None)
    if not isinstance(stored_done, torch.Tensor) or tuple(stored_done.shape) != tuple(done.shape) or stored_done.dtype is not torch.bool:
        raise ValueError(f"next.done must be bool with shape {tuple(done.shape)}.")
    if not torch.equal(stored_done, done):
        raise ValueError("next.done must equal next.terminated OR next.truncated.")

    for name in ("trajectory_id", "step_in_trajectory"):
        value = tensordict.get(("collector", name), None)
        if not isinstance(value, torch.Tensor) or value.dtype not in (torch.int32, torch.int64) or tuple(value.shape) != (batch, 1):
            raise ValueError(f"collector.{name} must be integer with shape (B,1).")
