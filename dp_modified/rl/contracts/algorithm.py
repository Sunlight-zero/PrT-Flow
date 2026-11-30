"""Algorithm-neutral RL lifecycle contracts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from dp_modified.core.policy_artifacts import PolicyArtifactTemplate
from dp_modified.policy.protocols import EvaluationPolicy
from dp_modified.rl.contracts.collection import CollectedBatch
from dp_modified.rl.contracts.training import RLDataPipelineCheckpoint, RLTrainingHost
from dp_modified.rl.contracts.types import RLProgress, RLUpdateResult


class RLAlgorithm(Protocol):
    """Own method-specific policies, workflow, losses, and optimizer state."""

    @property
    def evaluation_policy(self) -> EvaluationPolicy:
        """Return actor-only policy state for environment evaluation."""

        ...


    @property
    def policy_artifact_template(self) -> PolicyArtifactTemplate | None:
        """Return portable Actor metadata, or ``None`` for non-portable policies."""

        ...

    def run(self, host: RLTrainingHost) -> None:
        """Run the complete finite workflow through a shared training host.

        Args:
            host: ``RLTrainer`` host providing collection, metrics, cadence,
                evaluation, checkpoint, and resource services.

        Returns:
            ``None`` after all configured method steps have committed.
        """

        ...

    def policy_state_dict(self) -> Mapping[str, object]:
        """Return actor state sufficient for standalone evaluation."""

        ...

    def algorithm_state_dict(self) -> Mapping[str, object]:
        """Return method-private optimizer, RNG, and workflow state."""

        ...

    def data_pipeline_checkpoint(self) -> RLDataPipelineCheckpoint | None:
        """Return small pipeline state plus run-local artifact references."""

        ...

    def load_policy_state_dict(self, state: Mapping[str, object]) -> None:
        """Load actor-only state from a model or full-state checkpoint."""

        ...

    def load_algorithm_state_dict(self, state: Mapping[str, object]) -> None:
        """Load method-private state from a full-state checkpoint."""

        ...

    def load_data_pipeline_checkpoint(self, checkpoint: RLDataPipelineCheckpoint | None) -> None:
        """Load pipeline metadata and validated artifact references."""

        ...


__all__ = ["RLAlgorithm", "RLProgress", "RLUpdateResult", "CollectedBatch"]
