"""Mergeable numerical reductions with explicit denominators and missing values."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from dp_modified.diagnostics.types import DiagnosticReport


@dataclass
class SampleStatistics:
    """Exact scalar samples plus sum/count and square-sum/count statistics."""

    total: float = 0.0
    sum_squared: float = 0.0
    count: int = 0
    samples: list[float] = field(default_factory=list)

    def add(self, value: float) -> None:
        """Add finite value to sufficient statistics and exact P95; return None."""
        if not math.isfinite(value):
            raise ValueError("diagnostic sample must be finite")
        self.total += value
        self.sum_squared += value * value
        self.count += 1
        self.samples.append(value)

    def merge(self, other: SampleStatistics) -> None:
        """Merge other disjoint samples without averaging RMS/P95; return None."""
        self.total += other.total
        self.sum_squared += other.sum_squared
        self.count += other.count
        self.samples.extend(other.samples)

    def mean(self) -> float | None:
        """Return sample mean or None for empty statistics."""
        return self.total / self.count if self.count else None

    def rms(self) -> float | None:
        """Return sqrt(square sum/count), or None with no valid samples."""
        return math.sqrt(self.sum_squared / self.count) if self.count else None

    def p95(self) -> float | None:
        """Return exact NumPy linear-interpolated P95, or None when empty."""
        return float(np.quantile(self.samples, 0.95, method="linear")) if self.count else None


@dataclass
class RatioStatistics:
    """Mergeable ratio whose numerator/denominator remain observable."""

    numerator: float = 0.0
    denominator: float = 0.0

    def merge(self, other: RatioStatistics) -> None:
        """Sum other's numerator/denominator into this ratio; return None."""
        self.numerator += other.numerator
        self.denominator += other.denominator

    def value(self) -> float | None:
        """Return finite ratio or None for zero denominator."""
        if not math.isfinite(self.numerator) or not math.isfinite(self.denominator) or self.denominator < 0:
            raise ValueError("ratio statistics must be finite with nonnegative denominator")
        return self.numerator / self.denominator if self.denominator else None
def combine_reports(reports: tuple[DiagnosticReport | None, ...]) -> DiagnosticReport | None:
    """Combine owner reports at one safe commit, preserving typed local evidence.

    Args: reports: Optional independently named owner reports. Returns: Combined
        finite report or None; duplicate scalar names with different values fail.
    """
    present = tuple(report for report in reports if report is not None)
    if not present:
        return None
    metrics: dict[str, float | int] = {}
    for report in present:
        for name, value in report.metrics.items():
            if name in metrics and metrics[name] != value:
                raise ValueError("conflicting diagnostic report scalar")
            metrics[name] = value
    return DiagnosticReport(metrics, episodes=tuple(episode for report in present for episode in report.episodes), definitions=tuple(definition for report in present for definition in report.definitions), traces=tuple(trace for report in present for trace in report.traces), capabilities=tuple(sorted({capability for report in present for capability in report.capabilities})), missing_capabilities={key: value for report in present for key, value in report.missing_capabilities.items()}, protocol={key: value for report in present for key, value in report.protocol.items()}, trace_initials=tuple(initial for report in present for initial in report.trace_initials), tensor_evidence=tuple(evidence for report in present for evidence in report.tensor_evidence))
