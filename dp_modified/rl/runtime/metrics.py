"""Committed numeric metric publication and bounded episode logging windows."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from dp_modified.rl.collection.episode_statistics import episode_metrics
from dp_modified.rl.contracts.collection import EpisodeOutcome, DiscardedEpisode
from dp_modified.rl.contracts.types import MetricValue, RLProgress
from dp_modified.rl.runtime.progress import next_due
from dp_modified.rl.runtime.updates import PendingUpdate
from dp_modified.training.loggers import LocalMetricLogger, WandbLogger
from dp_modified.training.logging_types import LoggingCoordinates


def write_metric_schema(run_dir: Path) -> None:
    """Describe metric meanings and aggregation at run initialization.

    Args:
        run_dir: Existing run directory receiving metrics-schema.json.
    Returns:
        None.
    """
    (run_dir / "metrics-schema.json").write_text(json.dumps({
        "version": 3,
        "episode_statistics": "completed episodes at explicitly committed rows",
        "success_denominator": "completed episodes with task-defined success",
        "episode_return": "undiscounted actual training-environment primitive rewards",
        "diagnostics_aggregation": "last measured value per key within one safe logical commit; no cross-commit fill",
        "optimizer_coordinate": "committed optimizer.step calls; PPO rolled-back actor/IL probe calls excluded; independent of metrics",
        "learner_updates": "completed learner update units; joint minibatch once, separate actor/critic calls separately",
        "decision_transitions": "explicitly consumed decision-kind rows only",
        "collection_rounds": "fully consumed nonempty collection receipts",
    }, indent=2) + "\n", encoding="utf-8")


class CommittedMetricPublisher:
    """Publish committed measurements without selecting or running algorithms.

    Update metrics use the last measured value per key within the current safe
    commit, not a mean and not forward filling across commits. Episode windows
    span commits until a macro log is emitted. Lifecycle counters are supplied
    by the host and cannot be replaced by learner metric keys.
    """

    def __init__(self, *, every_steps: int, step_every_updates: int) -> None:
        """Initialize publication cadence and empty episode windows.

        Args:
            every_steps: Lifecycle-step spacing for macro logs; zero disables.
            step_every_updates: Positive optimizer-coordinate spacing for detail.
        Returns:
            None.
        """
        self.every_steps = every_steps
        self.step_every_updates = step_every_updates
        self.next_log = next_due(0, every_steps)
        self._episode_outcomes_since_log: list[EpisodeOutcome] = []
        self._discarded_episodes_since_log: list[DiscardedEpisode] = []
        self._collection_since_log = False

    def record_collection(self, outcomes: Sequence[EpisodeOutcome],
                          discarded: Sequence[DiscardedEpisode]) -> None:
        """Accumulate already committed episode facts until the next macro log.

        Args:
            outcomes: Completed episodes with task-owned returns and success.
            discarded: Unfinished episodes dropped at an explicit boundary.
        Returns:
            None; even an empty consumed collection marks the window observed.
        """
        self._episode_outcomes_since_log.extend(outcomes)
        self._discarded_episodes_since_log.extend(discarded)
        self._collection_since_log = True

    def publish(self, updates: Sequence[PendingUpdate], *, progress: RLProgress,
                elapsed_seconds: float, logger: LocalMetricLogger, wandb: WandbLogger) -> None:
        """Write detail rows and due macro logs using committed coordinates.

        Args:
            updates: Ordered validated scalar snapshots from this safe commit.
            progress: Counts after every supplied update and collection is committed.
            elapsed_seconds: Monotonic seconds since fit began, or zero before fit.
            logger: Local JSON/CSV sink.
            wandb: Enabled or disabled W&B sink.
        Returns:
            None; emitted macro logs advance cadence and clear episode windows.
        """
        common: dict[str, MetricValue] = {
            "train/run_steps": progress.run_steps,
            "train/env_steps": progress.env_steps,
            "train/update_steps": progress.update_steps,
            "train/collected_batches": progress.collected_batches,
            "train/stage_steps": progress.stage_steps,
            "train/learner_updates": progress.learner_updates,
            "train/decision_transitions": progress.decision_transitions,
            "train/collection_rounds": progress.collection_rounds,
            "system/fit_elapsed_seconds": elapsed_seconds,
        }
        merged: dict[str, MetricValue] = {}
        if self._collection_since_log:
            merged.update(episode_metrics(self._episode_outcomes_since_log, self._discarded_episodes_since_log))
        detailed_logged = False
        update_step = progress.update_steps - sum(item.optimizer_steps for item in updates)
        for update in updates:
            metrics = update.metrics
            merged.update(metrics)
            update_step += update.optimizer_steps
            if update_step % self.step_every_updates == 0:
                coordinates = LoggingCoordinates(
                    lifecycle_step=progress.run_steps,
                    optimizer_step=update_step,
                    environment_step=progress.env_steps,
                )
                context = {"train/stage": progress.stage}
                detailed = {**metrics, **common, "train/update_steps": update_step}
                logger.log_step_metrics(detailed, coordinates=coordinates, context=context)
                wandb.log_step_metrics(detailed, coordinates=coordinates, context=context)
                detailed_logged = update_step == progress.update_steps
        if (updates or self._collection_since_log) and self.next_log is not None and progress.run_steps >= self.next_log:
            coordinates = LoggingCoordinates(
                lifecycle_step=progress.run_steps,
                optimizer_step=progress.update_steps,
                environment_step=progress.env_steps,
            )
            context = {"train/stage": progress.stage}
            logger.log_metrics({**common, **merged}, coordinates=coordinates, context=context)
            if not detailed_logged or self._collection_since_log:
                wandb.log_metrics({**common, **merged}, coordinates=coordinates, context=context)
            self.next_log = next_due(progress.run_steps, self.every_steps)
            self._episode_outcomes_since_log.clear()
            self._discarded_episodes_since_log.clear()
            self._collection_since_log = False
