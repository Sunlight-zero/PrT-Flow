"""Common environment evaluation lifecycle."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import torch

from dp_modified.core.types import EvalResult, ProgressUpdate
import math
from dp_modified.policy.protocols import EvaluationPolicy, SeededEvaluationPolicy
from dp_modified.diagnostics.types import DiagnosticOptions, DiagnosticThresholds
from dp_modified.eval.diagnostic_session import EvaluationDiagnosticSession


ProgressCallback = Callable[[ProgressUpdate], None]


@runtime_checkable
class EvaluationRunner(Protocol):
    """Neutral task/generic evaluation runner contract."""

    def run(
        self,
        policy: EvaluationPolicy,
        *,
        epoch: int | None = None,
        progress: ProgressCallback | None = None,
    ) -> EvalResult:
        """Run one bounded evaluation session and return scalar metrics."""

        ...


class BaseEvaluator(ABC):
    """Run task-specific evaluation behind one validated public contract."""

    diagnostic_options: DiagnosticOptions = DiagnosticOptions()
    diagnostic_thresholds: DiagnosticThresholds = DiagnosticThresholds()
    diagnostic_session: EvaluationDiagnosticSession

    @property
    @abstractmethod
    def progress_total(self) -> int | None:
        """Return the expected progress units, or None when unknown."""

    @torch.no_grad()
    def run(
        self,
        policy: EvaluationPolicy,
        *,
        epoch: int | None = None,
        progress: ProgressCallback | None = None,
    ) -> EvalResult:
        """Set evaluation mode, execute the task, validate, and restore mode."""

        was_training = getattr(policy, "training", None)
        self.diagnostic_session = EvaluationDiagnosticSession(self.diagnostic_options, self.diagnostic_thresholds, progress=progress)
        eval_method = getattr(policy, "eval", None)
        if callable(eval_method):
            eval_method()
        policy_seed = getattr(self, "policy_seed", None)
        seeded_policy = policy if isinstance(policy, SeededEvaluationPolicy) else None
        if seeded_policy is not None and policy_seed is not None:
            seeded_policy.begin_evaluation(int(policy_seed))
        try:
            result = self._run_task(policy=policy, epoch=epoch, progress=progress)
            self.diagnostic_session.attach(result)
            self.validate_result(result)
            return result
        finally:
            if seeded_policy is not None and policy_seed is not None:
                seeded_policy.end_evaluation()
            train_method = getattr(policy, "train", None)
            if callable(train_method) and isinstance(was_training, bool):
                train_method(was_training)

    @abstractmethod
    def _run_task(
        self,
        *,
        policy: EvaluationPolicy,
        epoch: int | None,
        progress: ProgressCallback | None,
    ) -> EvalResult:
        """Execute task-specific environment evaluation."""

    def validate_result(self, result: EvalResult) -> None:
        """Validate the repository-wide evaluation result labels."""

        validate_eval_result(result)


def validate_eval_result(result: EvalResult) -> None:
    """Validate finite evaluator measurements, optional success, and artifacts.

    Args:
        result: Numeric metrics requiring eval/reward. Undefined success may
            omit eval/success_rate; defined success rates must be within [0,1].
            Artifacts map names to existing files.
    Returns:
        None after validation, without changing the result.
    """
    if "eval/reward" not in result.metrics:
        raise ValueError("Evaluator result is missing required metric 'eval/reward'.")
    for key, value in result.metrics.items():
        if not isinstance(key, str) or not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError("Evaluator metrics must map strings to scalar numbers.")
        if not math.isfinite(value):
            raise FloatingPointError(f"Evaluator metric {key!r} must be finite.")
        if key.endswith("success_rate") and not 0.0 <= value <= 1.0:
            raise ValueError(f"Evaluator success rate {key!r} must be within [0,1].")
    for key, path in result.artifacts.items():
        if not isinstance(key, str):
            raise TypeError("Evaluator artifact names must be strings.")
        if not path.is_file():
            raise ValueError(f"Evaluator artifact does not exist: {path}")
