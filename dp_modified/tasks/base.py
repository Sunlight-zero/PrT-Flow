"""Task construction template and data contract validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Sized, TypeVar, cast

import torch
from torch.utils.data import Dataset

from dp_modified.core.horizon import Horizon
from dp_modified.core.specs import ModelSpec
from dp_modified.core.types import BatchDict
from dp_modified.data.normalizer import Normalizer
from dp_modified.data.assets import DatasetAssetManifest
from dp_modified.eval.base import BaseEvaluator
from dp_modified.diagnostics.types import DiagnosticOptions


def validate_evaluation_options(options: Mapping[str, object], *, allowed: set[str], protocols: set[str]) -> None:
    """Validate the task-owned evaluator vocabulary before constructing a rollout.

    Args:
        options: Public evaluator settings supplied by IL or RL composition.
        allowed: Finite set owned by the concrete task evaluator.
        protocols: Supported explicit protocol names for this task.
    Returns:
        None after rejecting unknown keys, removed vocabulary, and unsupported protocols.
    """
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unsupported task evaluation options: {sorted(unknown)}.")
    if "protocol" in options and (not isinstance(options["protocol"], str) or options["protocol"] not in protocols):
        raise ValueError(f"unsupported task evaluation protocol: {options['protocol']!r}.")


@dataclass(frozen=True)
class DatasetLimits:
    """Optional dataset limits derived from trainer settings."""

    max_train_samples: int | None = None
    max_val_samples: int | None = None


@dataclass
class TaskDataBundle:
    """Task-owned data, normalization, and model shape resources."""

    horizon: Horizon
    train_dataset: Dataset[BatchDict]
    val_dataset: Dataset[BatchDict]
    normalizer: Normalizer
    model_spec: ModelSpec
    asset_manifest: DatasetAssetManifest | None = None


@dataclass(frozen=True)
class EvaluatorBuildContext:
    """Shared resources available while constructing a task evaluator."""

    output_dir: Path
    device: torch.device
    horizon: Horizon
    model_spec: ModelSpec
    diagnostics: DiagnosticOptions = DiagnosticOptions()


TaskOptionsT = TypeVar("TaskOptionsT", covariant=True)


class BaseTask(ABC, Generic[TaskOptionsT]):
    """Build task resources through one shared validated lifecycle."""

    def __init__(self, options: Mapping[str, object]) -> None:
        self.options = self.validate_options(options)
        self._model_spec: ModelSpec | None = None

    @property
    def model_spec(self) -> ModelSpec:
        """Return the task model contract, constructing it only once."""

        if self._model_spec is None:
            self._model_spec = self.build_model_spec()
        return self._model_spec

    def build_data(self, *, horizon: Horizon, limits: DatasetLimits) -> TaskDataBundle:
        """Build and validate datasets, normalizer, and model specification."""

        model_spec = self.model_spec
        train_dataset, val_dataset = self.build_datasets(horizon=horizon, limits=limits)
        normalizer = self.build_normalizer(train_dataset=train_dataset, model_spec=model_spec)
        self.validate_data_contract(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            model_spec=model_spec,
            horizon=horizon,
        )
        return TaskDataBundle(
            horizon=horizon,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            normalizer=normalizer,
            model_spec=model_spec,
        )

    @abstractmethod
    def validate_options(self, options: Mapping[str, object]) -> TaskOptionsT:
        """Convert raw YAML task options to a frozen task dataclass."""

    @abstractmethod
    def build_model_spec(self) -> ModelSpec:
        """Return observation modalities, shapes, and action dimension."""

    @abstractmethod
    def build_datasets(
        self,
        *,
        horizon: Horizon,
        limits: DatasetLimits,
    ) -> tuple[Dataset[BatchDict], Dataset[BatchDict]]:
        """Build train and validation datasets."""

    @abstractmethod
    def build_normalizer(
        self,
        *,
        train_dataset: Dataset[BatchDict],
        model_spec: ModelSpec,
    ) -> Normalizer:
        """Build task-specific observation and action normalization."""

    @abstractmethod
    def build_evaluator(
        self,
        *,
        context: EvaluatorBuildContext,
        options: Mapping[str, object],
    ) -> BaseEvaluator | None:
        """Build the task evaluator, or None when evaluation is disabled."""

    def validate_data_contract(
        self,
        *,
        train_dataset: Dataset[BatchDict],
        val_dataset: Dataset[BatchDict],
        model_spec: ModelSpec,
        horizon: Horizon,
    ) -> None:
        """Check task batches against the repository-wide labels and shapes."""

        if len(cast(Sized, train_dataset)) == 0:
            raise ValueError("Training dataset must not be empty.")
        for split, dataset in (("train", train_dataset), ("validation", val_dataset)):
            if len(cast(Sized, dataset)) == 0:
                continue
            sample = dataset[0]
            if set(sample) - {"obs", "action", "metadata"}:
                raise ValueError(f"{split} batch has unsupported top-level labels: {set(sample)}")
            if set(sample["obs"]) != set(model_spec.observation.fields):
                raise ValueError(
                    f"{split} observation keys {set(sample['obs'])} do not match "
                    f"ModelSpec {set(model_spec.observation.fields)}."
                )
            for key, field in model_spec.observation.fields.items():
                tensor = sample["obs"][key]
                if tuple(tensor.shape) != (horizon.obs_steps, *field.shape):
                    raise ValueError(
                        f"{split} observation {key!r} has shape {tuple(tensor.shape)}, "
                        f"expected {(horizon.obs_steps, *field.shape)}."
                    )
            action = sample["action"]
            if tuple(action.shape) != (horizon.pred_steps, model_spec.action_dim):
                raise ValueError(
                    f"{split} action has shape {tuple(action.shape)}, "
                    f"expected {(horizon.pred_steps, model_spec.action_dim)}."
                )
