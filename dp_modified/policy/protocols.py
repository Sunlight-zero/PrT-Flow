"""Policy-facing neutral capabilities shared by IL and RL adapters."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Protocol, runtime_checkable

from tensordict import TensorDictBase

from dp_modified.core.types import ActionOutput, ObsBatch


@runtime_checkable
class EnvironmentPolicy(Protocol):
    """Execute a current environment observation and write an action."""

    def act(
        self,
        tensordict: TensorDictBase,
        *,
        deterministic: bool,
    ) -> TensorDictBase:
        """Return a TensorDict containing an executable ``action`` field.

        Args:
            tensordict: Current observation TensorDict.  Nested observation
                fields and their batch shapes are defined by the environment
                spec; no concrete task key is assumed here.
            deterministic: Select deterministic or stochastic interaction
                behavior explicitly for this call.

        Returns:
            The same or a new TensorDict with float action data under the
            ``action`` key, shaped as the environment action spec requires.
        """

        ...


@runtime_checkable
class EvaluationPolicy(Protocol):
    """Neutral policy contract consumed by task evaluators.

    The returned executable action is always a float32 chunk with shape
    ``(B, Ta, Da)`` and ``action_pred`` is the complete prediction with shape
    ``(B, Tp, Da)``.  Evaluators must not depend on a learner, critic, or
    optimizer implementation.
    """

    def predict_action(self, obs: ObsBatch) -> ActionOutput:
        """Predict an executable action chunk for a batched observation.

        Args:
            obs: Task-defined observation tensors with batch/time dimensions.

        Returns:
            ActionOutput containing float action tensors with the shapes
            described by this protocol.
        """

        ...


@dataclass(frozen=True)
class BinaryActionMetricCodecSpec:
    """Task-neutral endpoint codec used only for executed-action diagnostics.

    Args:
        action_indices: Ordered binary coordinates in the external action.
        negative_value: Raw controller endpoint represented by bit zero.
        positive_value: Raw controller endpoint represented by bit one.
        endpoint_tolerance: Positive absolute matching tolerance.
    """

    action_indices: tuple[int, ...]
    negative_value: float
    positive_value: float
    endpoint_tolerance: float

    def __post_init__(self) -> None:
        """Reject malformed indices or ambiguous endpoint semantics.

        Returns:
            ``None`` after all static codec fields are validated.
        """

        if not self.action_indices or len(set(self.action_indices)) != len(
            self.action_indices
        ):
            raise ValueError("binary metric action indices must be non-empty and unique.")
        if any(
            not isinstance(index, int) or isinstance(index, bool) or index < 0
            for index in self.action_indices
        ):
            raise ValueError("binary metric action indices must be non-negative integers.")
        values = (self.negative_value, self.positive_value, self.endpoint_tolerance)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in values
        ):
            raise ValueError("binary metric endpoints and tolerance must be finite numbers.")
        if self.negative_value == self.positive_value or self.endpoint_tolerance <= 0.0:
            raise ValueError("binary metric endpoints must differ and tolerance must be positive.")


@dataclass(frozen=True)
class PolicyRolloutSpec:
    """Static contract whose predicted action token zero is executable."""

    observation_steps: int
    prediction_steps: int
    action_steps: int
    latency_steps: int
    action_dim: int
    action_alignment: Literal["future"]

    def __post_init__(self) -> None:
        """Validate future-action horizon and executable-prefix invariants."""

        for name, value in (
            ("observation_steps", self.observation_steps),
            ("prediction_steps", self.prediction_steps),
            ("action_steps", self.action_steps),
            ("action_dim", self.action_dim),
        ):
            if value <= 0:
                raise ValueError(f"PolicyRolloutSpec {name} must be positive, got {value}.")
        if self.latency_steps < 0:
            raise ValueError("PolicyRolloutSpec latency_steps must be non-negative.")
        if self.action_steps > self.prediction_steps:
            raise ValueError("PolicyRolloutSpec action_steps must be <= prediction_steps.")
        if self.action_alignment != "future":
            raise ValueError(
                "PolicyRolloutSpec supports only action_alignment='future'."
            )


@runtime_checkable
class RolloutSpecifiedPolicy(Protocol):
    """Optional capability exposing a static temporal/action rollout contract."""

    @property
    def rollout_spec(self) -> PolicyRolloutSpec:
        """Return observation, prediction, execution, latency, and action dimensions."""

        ...


@runtime_checkable
class SeededEvaluationPolicy(Protocol):
    """Optional narrow contract for per-run stochastic evaluation RNG."""

    def begin_evaluation(self, seed: int) -> None:
        """Reset actor-owned evaluation randomness for one evaluator run."""

        ...

    def end_evaluation(self) -> None:
        """Clear transient evaluation randomness after a rollout session."""

        ...
