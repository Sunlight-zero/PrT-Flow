"""Minimal host protocol shared by real RL algorithms."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from dp_modified.rl.contracts.collection import CollectedBatch, ConsumedRows
from dp_modified.rl.contracts.types import RLProgress, RLUpdateResult


@dataclass(frozen=True)
class RLDataPipelineArtifact:
    """One run-local file in an RL data-pipeline checkpoint.

    Args:
        path: The live or immutable file represented by this artifact.
        copy_mode: The persistence contract for copying this file.
        sha256: Optional lowercase SHA-256 evidence.  Live algorithm
            checkpoints may leave it unset; trainer snapshots and resume
            inputs must carry it.
    """

    path: Path
    copy_mode: Literal["byte_exact"]
    sha256: str | None = None


@dataclass(frozen=True)
class RLDataPipelineCheckpoint:
    """Small pipeline state plus typed run-local artifact references."""

    state: Mapping[str, object]
    artifacts: Mapping[str, RLDataPipelineArtifact]


class RLTrainingHost(Protocol):
    """Services exposed by ``RLTrainer`` without algorithm knowledge."""

    @property
    def progress(self) -> RLProgress:
        """Return the last committed shared progress."""

        ...

    def collect(self) -> Iterator[CollectedBatch]:
        """Yield validated canonical batches from the finite collector."""

        ...

    def record_update(
        self,
        result: RLUpdateResult,
        *,
        run_step: int,
        stage: str,
        stage_step: int,
    ) -> None:
        """Cache learner-owned metrics and counts for the next safe commit.

        Args:
            result: Numeric measurements and completed optimizer/learner counts.
            run_step: Future absolute logical commit coordinate.
            stage: Nonempty algorithm-owned phase label.
            stage_step: Positive phase-local coordinate.

        Returns:
            None; the host publishes only after ``commit_safe_step``.
        """

        ...

    def synchronize_collection_policy(self) -> None:
        """Copy current algorithm policy weights into the collector backend."""

        ...

    def write_step_artifact(
        self,
        *,
        name: str,
        payload: Mapping[str, object],
    ) -> Path:
        """Atomically persist one immutable run-local research artifact.

        Args:
            name: Unique filename below ``<run_dir>/research-artifacts``.
            payload: Typed, CPU-loadable mapping owned by the calling method.

        Returns:
            Final artifact path after an atomic same-directory replacement.
        """

        ...

    def commit_safe_step(
        self,
        *,
        run_step: int,
        stage: str,
        stage_step: int,
        env_steps: int = 0,
        collected_batches: int = 0,
        force_evaluation: bool = False,
        consumed: Sequence[ConsumedRows] = (),
    ) -> RLProgress:
        """Commit one complete logical step and run due host services."""

        ...

__all__ = ["RLDataPipelineArtifact", "RLDataPipelineCheckpoint", "RLTrainingHost"]
