"""Fully constructed resources consumed by training and standalone evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from torch.utils.data import Dataset

from dp_modified.core.horizon import Horizon
from dp_modified.core.policy_artifacts import PolicyArtifactTemplate
from dp_modified.core.specs import ModelSpec
from dp_modified.core.types import BatchDict
from dp_modified.eval.base import EvaluationRunner
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy


@dataclass
class ExperimentBundle:
    """Policy, datasets, horizon, and optional task evaluator."""

    horizon: Horizon
    model_spec: ModelSpec
    policy: VisuomotorPolicy
    train_dataset: Dataset[BatchDict]
    val_dataset: Dataset[BatchDict]
    evaluator: EvaluationRunner | None
    policy_artifact_template: PolicyArtifactTemplate | None = None
