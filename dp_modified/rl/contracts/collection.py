"""Canonical RL collection contracts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from tensordict import TensorDictBase


@dataclass(frozen=True)
class EpisodeIdentity:
    """Identity scoped by environment slot and reset/resume generation."""

    environment_slot: int
    trajectory_id: int
    generation: int


@dataclass(frozen=True)
class EpisodeOutcome:
    """A completed episode at one batch row, using actual primitive rewards."""

    identity: EpisodeIdentity
    completion_row: int
    success: bool | None
    primitive_return: float
    primitive_steps: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class DiscardedEpisode:
    """Observed incomplete episode abandoned at an existing reset boundary."""

    identity: EpisodeIdentity
    primitive_return: float
    primitive_steps: int
    reason: str


@dataclass(frozen=True)
class CollectionFacts:
    """Public observations independent of algorithm policy metadata.

    ``durations`` is int64 (B,) actual primitive step counts. Decision-level
    ``bootstrap_discounts`` is float32 (B,) preserving the collector's exact
    Bellman discount; primitive collectors may leave it absent. ``outcomes``
    complete at flattened row indices; ``discarded`` describe observed partial
    episodes abandoned by existing reset boundaries. Action coordinates
    describe represented values without transforming learner inputs.
    """

    durations: torch.Tensor
    transition_kind: Literal["primitive", "decision"]
    action_coordinates: Literal["environment", "normalized"]
    outcomes: tuple[EpisodeOutcome, ...] = ()
    discarded: tuple[DiscardedEpisode, ...] = ()
    bootstrap_discounts: torch.Tensor | None = None


@dataclass(frozen=True)
class BatchReceipt:
    """Host-issued token identifying a validated, finite collection batch."""

    sequence: int
    rows: int


@dataclass(frozen=True)
class ConsumedRows:
    """Explicit half-open row slice consumed at one safe commit."""

    receipt: BatchReceipt
    start: int
    stop: int


@dataclass(frozen=True)
class CollectedBatch:
    """One finite batch of validated canonical transitions.

    ``transitions`` has batch size ``(B,)`` and contains task-defined
    ``observation`` leaves, the executed ``action``, next reward/termination
    fields, and collector trajectory markers.  Algorithm-private policy
    metadata is carried in ``policy_metadata`` without making its schema
    part of the shared contract. ``facts`` carries public durations, bootstrap,
    and episode observations. ``receipt`` is issued by the host after validation
    and acknowledged using explicit row slices at a safe commit.
    """

    transitions: TensorDictBase
    policy_metadata: Mapping[str, torch.Tensor] | None = None
    facts: CollectionFacts | None = None
    receipt: BatchReceipt | None = None

    def consumed_rows(self, start: int = 0, stop: int | None = None) -> tuple[ConsumedRows, ...]:
        """Describe consumption for host-issued batches.

        Args:
            start: Inclusive flattened transition row.
            stop: Exclusive row, defaulting to the whole remaining batch.
        Returns:
            Explicit receipt slice, or no slice for direct collector consumers.
        """
        if self.receipt is None:
            return ()
        return (ConsumedRows(self.receipt, start, self.receipt.rows if stop is None else stop),)


class Collector(Protocol):
    """Finite collector seam used by the shared RL training host."""

    def __iter__(self) -> Iterator[CollectedBatch]:
        """Yield finite canonical transition batches."""

        ...

    def update_policy_weights(self) -> None:
        """Synchronize updated algorithm policy weights into collection."""

        ...

    def state_dict(self) -> Mapping[str, object]:
        """Return backend counters and safe resume state."""

        ...

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore backend counters and safe resume state."""

        ...

    def on_resume_boundary(self, *, trajectory_id: int) -> None:
        """Start a new trajectory after full-state resume."""

        ...

    def shutdown(self) -> None:
        """Close collector and owned environment resources."""

        ...


__all__ = ["BatchReceipt", "CollectedBatch", "CollectionFacts", "Collector", "ConsumedRows",
           "DiscardedEpisode", "EpisodeIdentity", "EpisodeOutcome"]
