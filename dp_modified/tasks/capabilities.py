"""Optional task capabilities that do not enlarge ``BaseTask``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from dp_modified.core.specs import ModelSpec
from dp_modified.data.normalizer import Normalizer
from dp_modified.data.assets import DatasetAssetManifest
from dp_modified.data.offline_transitions import OfflineTransitionSource
from dp_modified.envs.base import EnvironmentFactory, SuccessSpec


@dataclass(frozen=True)
class EnvironmentBuildContext:
    """Shared immutable information needed to build a task environment.

    ``ModelSpec`` describes observation fields and action dimension only.  The
    context intentionally contains no learner, replay, logger, or output-path
    state so the resulting factory remains reusable by IL evaluation and RL
    collection.
    """

    model_spec: ModelSpec


@dataclass(frozen=True)
class OfflineTransitionBuildContext:
    """Neutral context used to build a task's prepared RL data view."""

    model_spec: ModelSpec


@runtime_checkable
class OfflineTransitionProvider(Protocol):
    """Optional task capability exposing prepared one-step transitions."""

    def build_offline_transition_source(
        self,
        *,
        context: OfflineTransitionBuildContext,
    ) -> OfflineTransitionSource | None:
        """Return a validated source, or ``None`` when this run has none."""

        ...


@runtime_checkable
class PolicyNormalizerProvider(Protocol):
    """Optional capability exposing the normalizer used by an online policy."""

    def build_policy_normalizer(self, *, model_spec: ModelSpec) -> Normalizer:
        """Return a task-owned initial normalizer for an online RL policy."""

        ...


@runtime_checkable
class EvaluationModelSpecProvider(Protocol):
    """Optional task-owned deployment dimensions without training data loading."""

    def build_evaluation_model_spec(self) -> ModelSpec:
        """Return the task's observation/action contract for standalone evaluation.

        Args:
            None; reads task-owned deployment assets or environment spaces.
        Returns:
            The same observation field semantics and action dimensions as the
            training model spec, without requiring training samples.
        """
        ...


@runtime_checkable
class DatasetAssetProvider(Protocol):
    """Task-owned finite data provenance capability, independent of learners."""

    def dataset_asset_manifest(self) -> DatasetAssetManifest:
        """Return current logical source identities with locating paths and hashes.

        Args:
            None; reads only this task's declared source assets.
        Returns:
            Versioned manifest of the actual data and normalization sources.
        """
        ...


@runtime_checkable
class EnvironmentProvider(Protocol):
    """Optional capability for reusable task-owned environment construction."""

    def build_environment_factory(
        self,
        *,
        context: EnvironmentBuildContext,
    ) -> EnvironmentFactory:
        """Build a raw environment factory for this task.

        Args:
            context: Shared model contract needed to validate task dimensions.

        Returns:
            A factory producing fresh Gymnasium environments with task-owned
            reset, reward, success, and action semantics.
        """

        ...


__all__ = [
    "DatasetAssetProvider",
    "EnvironmentBuildContext",
    "EnvironmentProvider",
    "EvaluationModelSpecProvider",
    "OfflineTransitionBuildContext",
    "OfflineTransitionProvider",
    "PolicyNormalizerProvider",
    "SuccessProvider",
]


@runtime_checkable
class SuccessProvider(Protocol):
    """Optional task capability describing environment-level success."""

    @property
    def success_spec(self) -> SuccessSpec:
        """Return explicit step-success extraction and monitor semantics.

        Returns:
            Task-owned success definition shared with its environment factory.
        """

        ...
