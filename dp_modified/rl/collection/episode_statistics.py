"""Observation-only episode accounting and finite batch receipt transactions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import torch

from dp_modified.rl.contracts.collection import (
    BatchReceipt, CollectionFacts, ConsumedRows, DiscardedEpisode,
    EpisodeIdentity, EpisodeOutcome,
)
from dp_modified.rl.collection.multi_step_environment import MultiStepResult


@dataclass
class _PartialEpisode:
    primitive_return: float = 0.0
    primitive_steps: int = 0
    success: bool | None = None


class EpisodeAccumulator:
    """Collector-owned accounting; never steps, resets, or samples an environment."""

    def __init__(self) -> None:
        """Initialize empty partial episodes and reset generation; return None."""
        self.generation = 0
        self._partial: dict[EpisodeIdentity, _PartialEpisode] = {}
        self._discarded: list[DiscardedEpisode] = []

    def observe(
        self, *, environment_slot: int, trajectory_id: int, row: int,
        primitive_rewards: Sequence[float], success: bool | None,
        terminated: bool, truncated: bool,
    ) -> EpisodeOutcome | None:
        """Accumulate actual rewards and return an outcome only at a real end.

        Args:
            environment_slot: Stable vector environment index.
            trajectory_id: Collector's existing episode coordinate.
            row: Completion position in the current flattened batch.
            primitive_rewards: Actual undiscounted rewards, one per executed step.
            success: Task-defined success, or None when undefined.
            terminated: Original environment terminal flag.
            truncated: Original environment truncation flag.
        Returns:
            Completed outcome, or None while the episode remains incomplete.
        """
        rewards = tuple(float(value) for value in primitive_rewards)
        if not rewards or any(not math.isfinite(value) for value in rewards):
            raise ValueError("primitive rewards must be nonempty and finite.")
        if success is not None and not isinstance(success, bool):
            raise TypeError("episode success must be bool or None.")
        identity = EpisodeIdentity(environment_slot, trajectory_id, self.generation)
        partial = self._partial.setdefault(identity, _PartialEpisode(success=success))
        if (partial.success is None) != (success is None):
            raise ValueError("task success definition changed inside an episode.")
        partial.primitive_return += sum(rewards)
        partial.primitive_steps += len(rewards)
        if success is not None:
            partial.success = bool(partial.success or success)
        if not (terminated or truncated):
            return None
        del self._partial[identity]
        return EpisodeOutcome(identity, row, partial.success, partial.primitive_return,
                              partial.primitive_steps, terminated, truncated)

    def discard(self, reason: str) -> None:
        """Abandon observed partial episodes at an existing boundary; return None.

        Args:
            reason: Reset, evaluation, or resume boundary description.
        Returns:
            None; discarded observations are drained with the next batch.
        """
        if not reason:
            raise ValueError("discard reason must be nonempty.")
        self._discarded.extend(DiscardedEpisode(identity, partial.primitive_return,
                                               partial.primitive_steps, reason)
                               for identity, partial in self._partial.items())
        self._partial.clear()
        self.generation += 1

    def drain_discarded(self) -> tuple[DiscardedEpisode, ...]:
        """Return and clear boundary observations, without changing environment state."""
        result = tuple(self._discarded)
        self._discarded.clear()
        return result

    def restore_generation(self, generation: int) -> None:
        """Restore identity origin, dropping unfinished accounting at resume.

        Args:
            generation: Validated saved nonnegative identity generation. It
                counts observed reset boundaries, not historical episodes.
        Returns:
            None after clearing partial and queued discarded observations;
            the existing collector resume/reset hook starts a newer generation.
        """
        if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
            raise ValueError("episode generation must be a nonnegative integer.")
        self.generation = generation
        self._partial.clear()
        self._discarded.clear()


def parse_episode_generation(state: Mapping[str, object]) -> int:
    """Parse the current collector's required identity-generation field.

    Args:
        state: Deserialized current method-owned collector state.
    Returns:
        Nonnegative saved generation; unknown historical inputs require conversion.
    """
    generation = state.get("episode_generation")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
        raise ValueError("collector episode_generation must be a nonnegative integer; convert historical state first.")
    return generation


def validate_collection_facts(facts: CollectionFacts, rows: int) -> None:
    """Validate aligned public observations before issuing a receipt.

    Args:
        facts: Durations int64 (B,), completed outcomes, and discarded episodes.
        rows: Exact transition batch length B.
    Returns:
        None after shape, finite-value, identity, and completion validation.
    """
    if facts.durations.dtype != torch.int64 or tuple(facts.durations.shape) != (rows,):
        raise ValueError("collection durations must be int64 (B,).")
    if not bool((facts.durations > 0).all().item()):
        raise ValueError("collection durations must be positive.")
    discounts = facts.bootstrap_discounts
    if facts.transition_kind == "decision" and discounts is None:
        raise ValueError("decision facts require public bootstrap discounts.")
    if discounts is not None and (discounts.dtype != torch.float32 or tuple(discounts.shape) != (rows,)
        or not bool(torch.isfinite(discounts).all().item()) or not bool((discounts >= 0).all().item())):
        raise ValueError("bootstrap discounts must be finite nonnegative float32 (B,).")
    if facts.transition_kind not in {"primitive", "decision"} or facts.action_coordinates not in {"environment", "normalized"}:
        raise ValueError("unknown transition kind or action coordinates.")
    identities: set[EpisodeIdentity] = set()
    for outcome in facts.outcomes:
        if outcome.identity in identities:
            raise ValueError("duplicate completed episode identity.")
        identities.add(outcome.identity)
        if not 0 <= outcome.completion_row < rows or not (outcome.terminated or outcome.truncated):
            raise ValueError("episode must complete at a valid row with an original end flag.")
        if outcome.success is not None and not isinstance(outcome.success, bool):
            raise TypeError("episode success must be bool or None.")
        if outcome.primitive_steps <= 0 or not math.isfinite(outcome.primitive_return):
            raise ValueError("episode return/length must be finite and positive-length.")
    for discarded in facts.discarded:
        if discarded.primitive_steps <= 0 or not math.isfinite(discarded.primitive_return) or not discarded.reason:
            raise ValueError("discarded episode must describe finite observed steps and a reason.")


def chunk_collection_facts(
    accumulator: EpisodeAccumulator, results: Sequence[MultiStepResult],
    trajectory_ids: Sequence[int], environment_slots: Sequence[int], *, normalized: bool,
) -> CollectionFacts:
    """Observe chunk results without touching policy or environment state.

    Args:
        accumulator: Collector-owned partial episode observations.
        results: Flattened B actual environment chunk results.
        trajectory_ids: B pre-action collector episode coordinates.
        environment_slots: B stable vector indices in the same flattened order.
        normalized: Whether the represented transition action is normalized.
    Returns:
        Public decision facts with int64 (B,) actual durations.
    """
    if len(results) != len(trajectory_ids) or len(results) != len(environment_slots):
        raise ValueError("chunk facts require batch-aligned results and identities.")
    outcomes: list[EpisodeOutcome] = []
    for row, (result, trajectory, slot) in enumerate(zip(results, trajectory_ids, environment_slots, strict=True)):
        if len(result.primitive_rewards) != result.executed_steps:
            raise ValueError("primitive rewards must align with actual duration.")
        outcome = accumulator.observe(environment_slot=slot, trajectory_id=trajectory, row=row,
            primitive_rewards=result.primitive_rewards.tolist(),
            success=result.success if result.success_defined else None,
            terminated=result.terminated, truncated=result.truncated)
        if outcome is not None:
            outcomes.append(outcome)
    return CollectionFacts(torch.tensor([result.executed_steps for result in results], dtype=torch.int64),
        "decision", "normalized" if normalized else "environment", tuple(outcomes), accumulator.drain_discarded(),
        torch.tensor([result.bootstrap_discount for result in results], dtype=torch.float32))


def episode_metrics(outcomes: Sequence[EpisodeOutcome], discarded: Sequence[DiscardedEpisode] = ()) -> dict[str, float | int]:
    """Reduce completed episodes with an explicit defined-success denominator.

    Args:
        outcomes: Completed episode observations committed exactly once.
        discarded: Incomplete observations at reset boundaries.
    Returns:
        Numeric counts; missing means/rates remain absent when their denominator is zero.
    """
    defined = [outcome for outcome in outcomes if outcome.success is not None]
    successes = sum(outcome.success is True for outcome in defined)
    metrics: dict[str, float | int] = {
        "train/episodes_completed": len(outcomes), "train/episodes_success_defined": len(defined),
        "train/episodes_successful": successes, "train/episodes_discarded": len(discarded),
    }
    if outcomes:
        metrics["train/episode_return"] = sum(item.primitive_return for item in outcomes) / len(outcomes)
        metrics["train/episode_length"] = sum(item.primitive_steps for item in outcomes) / len(outcomes)
    if defined:
        metrics["train/episode_success_rate"] = successes / len(defined)
    return metrics


class ReceiptLedger:
    """Host-owned staging of facts; validate consumption before mutating progress."""

    def __init__(self) -> None:
        """Initialize receipt sequence and pending facts; return None."""
        self._sequence = 0
        self._pending: dict[BatchReceipt, tuple[CollectionFacts, set[int]]] = {}
        self.committed_outcomes: tuple[EpisodeOutcome, ...] = ()
        self.committed_discarded: tuple[DiscardedEpisode, ...] = ()
        self.committed_decisions = 0
        self.completed_batches = 0

    @property
    def pending_batches(self) -> int:
        """Return the number of issued batches with uncommitted rows."""
        return len(self._pending)

    @property
    def pending_rows(self) -> int:
        """Return observed rows not yet consumed by a successful logical commit."""
        return sum(receipt.rows - len(consumed) for receipt, (_, consumed) in self._pending.items())

    def issue(self, facts: CollectionFacts, rows: int) -> BatchReceipt:
        """Validate facts and issue a unique token for B rows.

        Args:
            facts: Public observations associated with this batch.
            rows: B, the exact transition batch length.
        Returns:
            Token used only with explicit consumed row slices.
        """
        validate_collection_facts(facts, rows)
        receipt = BatchReceipt(self._sequence, rows)
        self._sequence += 1
        self._pending[receipt] = (facts, set())
        return receipt

    def validate(self, slices: Sequence[ConsumedRows]) -> None:
        """Reject unknown, empty, out-of-range, or overlapping row consumption.

        Args:
            slices: Half-open row ranges proposed for one safe commit.
        Returns:
            None with no mutation when all ranges are valid.
        """
        proposed: dict[BatchReceipt, set[int]] = {}
        for consumed in slices:
            if consumed.receipt not in self._pending:
                raise ValueError("unknown or already released batch receipt.")
            boundary = consumed.receipt.rows == 0 and consumed.start == consumed.stop == 0
            if not boundary and not 0 <= consumed.start < consumed.stop <= consumed.receipt.rows:
                raise ValueError("consumed row slice must be nonempty and within the batch.")
            rows = set(range(consumed.start, consumed.stop))
            previous = proposed.setdefault(consumed.receipt, set())
            if rows & (previous | self._pending[consumed.receipt][1]):
                raise ValueError("collection rows cannot be committed twice.")
            previous.update(rows)

    def commit(self, slices: Sequence[ConsumedRows]) -> dict[str, float | int]:
        """Publish only outcomes whose completion rows are consumed now.

        Args:
            slices: Explicit validated consumption ranges at a successful boundary.
        Returns:
            Public episode metrics for this commit, including zero sample counts.
        """
        self.validate(slices)
        outcomes: list[EpisodeOutcome] = []
        discarded: list[DiscardedEpisode] = []
        self.committed_decisions = 0
        self.completed_batches = 0
        for consumed in slices:
            facts, previous = self._pending[consumed.receipt]
            if facts.transition_kind == "decision":
                self.committed_decisions += consumed.stop - consumed.start
            if not previous:
                discarded.extend(facts.discarded)
            outcomes.extend(item for item in facts.outcomes if consumed.start <= item.completion_row < consumed.stop)
            previous.update(range(consumed.start, consumed.stop))
            if len(previous) == consumed.receipt.rows:
                self.completed_batches += int(consumed.receipt.rows > 0)
                del self._pending[consumed.receipt]
        self.committed_outcomes = tuple(outcomes)
        self.committed_discarded = tuple(discarded)
        return episode_metrics(outcomes, discarded)
