"""Neutral raw-environment construction contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import gymnasium


EnvironmentMode = Literal["train", "eval"]
EnvInfo = Mapping[str, object]


@dataclass(frozen=True)
class RewardSpec:
    """Optional environment-step reward discount contract.

    Args:
        discount: Discount applied once per raw environment transition.
        discount_unit: Unit represented by ``discount``.  The only shared
            environment contract is a raw environment step; decision-level
            discounts remain an algorithm-local option.
        bootstrap_on_truncation: Whether a truncation remains a continuing
            MDP transition for Bellman bootstrapping.
    """

    discount: float
    discount_unit: Literal["environment_step"]
    bootstrap_on_truncation: bool

    def __post_init__(self) -> None:
        """Reject non-finite or out-of-range environment discounts."""

        import math

        if not math.isfinite(float(self.discount)) or not 0.0 < float(self.discount) <= 1.0:
            raise ValueError("RewardSpec.discount must be finite and in (0, 1].")
        if self.discount_unit != "environment_step":
            raise ValueError("RewardSpec.discount_unit must be 'environment_step'.")
        if not isinstance(self.bootstrap_on_truncation, bool):
            raise ValueError("RewardSpec.bootstrap_on_truncation must be bool.")


@dataclass(frozen=True)
class SuccessSpec:
    """Task-owned success extraction and aggregation semantics."""

    defined: bool
    extractor: Callable[[EnvInfo], bool] | None = None
    monitor_key: str = "eval/reward"
    definition_id: str | None = None

    @property
    def semantic_definition_id(self) -> str:
        """Return explicit success identity without hashing a callable.

        Args:
            None; reads the task/factory owner's declared definition id.
        Returns:
            Undefined marker or nonempty versioned definition id. Defined
            custom extraction requires an explicit identity for checkpoint use.
        """
        if not self.defined:
            return "undefined:v1"
        if not isinstance(self.definition_id, str) or not self.definition_id:
            raise ValueError("defined success semantics require an explicit definition_id.")
        return self.definition_id

    def extract(self, info: EnvInfo) -> bool:
        """Extract one step success without conflating termination flags."""

        if not self.defined or self.extractor is None:
            return False
        return bool(self.extractor(info))


@runtime_checkable
class RewardSpecProvider(Protocol):
    """Factory capability exposing task-owned Bellman reward semantics."""

    @property
    def reward_spec(self) -> RewardSpec:
        """Return raw-step discount and truncation continuation semantics."""

        ...


@dataclass(frozen=True)
class ChunkTerminationSpec:
    """Task capability for success termination after a complete training chunk.

    Args:
        training_success_terminal: If true, any success within a fully executed
            chunk makes its final transition terminal in training mode only.
    """

    training_success_terminal: bool = False

    def __post_init__(self) -> None:
        """Validate the capability flag.

        Args:
            None; validates the configured flag.

        Returns:
            None when the flag is a bool; otherwise raises ValueError.
        """
        if not isinstance(self.training_success_terminal, bool):
            raise ValueError("training_success_terminal must be bool.")


@runtime_checkable
class ChunkTerminationSpecProvider(Protocol):
    """Optional factory capability consumed directly by chunk execution."""

    @property
    def chunk_termination_spec(self) -> ChunkTerminationSpec:
        """Return the task's training chunk termination contract.

        Args:
            None.

        Returns:
            Typed chunk termination settings, independent of algorithm names.
        """
        ...


class EnvironmentFactory(Protocol):
    """Create fresh Gymnasium environments with task-owned semantics.

    Implementations must return an independent environment on every call.
    The environment uses Gymnasium's five-value ``step`` contract and must be
    closed by the caller.  ``render_mode`` is fixed at construction time.
    """

    def make(
        self,
        *,
        mode: EnvironmentMode,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> gymnasium.Env[object, object]:
        """Create one fresh raw environment.

        Args:
            mode: Whether the environment is intended for training or
                evaluation.  The factory owns any task-specific distinction.
            render_mode: Optional Gymnasium render mode selected at creation.
            seed: Optional deterministic seed owned by the run composition.

        Returns:
            A fresh Gymnasium environment whose observations, actions, rewards,
            and termination flags follow the task contract.
        """

        ...
