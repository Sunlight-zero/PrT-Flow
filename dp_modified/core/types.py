"""Shared dataclasses used across the training stack."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

import torch

if TYPE_CHECKING:
    from dp_modified.diagnostics.types import DiagnosticEpisodeProgress, DiagnosticReport


class BatchMetadata(TypedDict, total=False):
    """Optional sample identity metadata ignored by the shared trainer."""

    episode_id: int
    timestep: int


class BatchDict(TypedDict):
    """Dataset batch contract; samples use the same labels without batch axes."""

    obs: dict[str, torch.Tensor]
    action: torch.Tensor
    metadata: NotRequired[BatchMetadata]


MetricScalar = float | int
MetricValue = torch.Tensor | float | int
MetadataScalar = str | int | float | bool | None


@dataclass(frozen=True)
class ProgressUpdate:
    """Task evaluation progress independent of episode identity semantics.

    Args:
        advance: Number of raw environment steps advanced by this update.
        total: Optional total raw-step budget.
        phase: Stable lifecycle phase name.
        fields: Numeric/string progress coordinates consumed by the trainer.
        diagnostics: Optional completed-episode evidence. Such events have zero
            advance; the lazy summary is evaluated only by a throttled publisher.
    """

    advance: int
    total: int | None = None
    phase: str = "evaluation"
    fields: dict[str, str | int | float] = field(default_factory=dict)
    diagnostics: DiagnosticEpisodeProgress | None = None


@dataclass
class EvalResult:
    """Environment evaluation metrics, artifacts, and opaque task metadata."""

    metrics: dict[str, MetricScalar]
    artifacts: dict[str, Path] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    diagnostics: DiagnosticReport | None = None


@dataclass
class ObsBatch:
    """Observation batch.

    Every tensor should use batch and time dimensions first: `(B, T, ...)`.
    """

    data: dict[str, torch.Tensor]

    @property
    def shape(self) -> torch.Size:
        """Return a legacy shape only when this batch has one observation leaf."""

        if len(self.data) != 1:
            raise AttributeError("multi-field ObsBatch values do not have one flat shape")
        return next(iter(self.data.values())).shape

    def to(self, device: torch.device, *, dtype: torch.dtype | None = None) -> "ObsBatch":
        """Move every observation leaf to ``device`` with an optional dtype."""

        return ObsBatch(
            data={
                key: value.to(device=device, dtype=dtype if dtype is not None else value.dtype)
                for key, value in self.data.items()
            }
        )

    def index_select(self, dim: int, index: torch.Tensor) -> "ObsBatch":
        """Index every observation leaf along one common batch dimension."""

        return ObsBatch(data={key: value.index_select(dim, index) for key, value in self.data.items()})


@dataclass
class ActionBatch:
    """Action trajectory batch with shape `(B, Tp, Da)`."""

    action: torch.Tensor


@dataclass
class Condition:
    """Backbone-ready observation condition.

    Different backbones may consume different fields. UNet-style models usually
    consume `global_cond`; Transformer-style models may consume `tokens` or
    `sequence_cond`.
    """

    global_cond: torch.Tensor | None = None
    sequence_cond: torch.Tensor | None = None
    tokens: torch.Tensor | None = None
    masks: dict[str, torch.Tensor] | None = None


@dataclass
class LossOutput:
    """Scalar training loss and metrics."""

    loss: torch.Tensor
    metrics: dict[str, MetricValue] = field(default_factory=dict)
    metadata: dict[str, MetadataScalar] = field(default_factory=dict)


@dataclass
class SampleOutput:
    """Generated trajectory and optional sampling diagnostics."""

    trajectory: torch.Tensor
    chain: list[torch.Tensor] | None = None
    metrics: dict[str, MetricValue] = field(default_factory=dict)
    metadata: dict[str, MetadataScalar] = field(default_factory=dict)


@dataclass
class ActionOutput:
    """Policy output used by eval runners.

    Attributes:
        action: Executable future-action prefix with shape `(B, Ta, Da)`.
        action_pred: Full future prediction with shape `(B, Tp, Da)`; token
            zero is the first executable action.
        metrics: Optional numeric inference metrics.
        metadata: Optional descriptive sampling context.
    """

    action: torch.Tensor
    action_pred: torch.Tensor
    metrics: dict[str, MetricValue] = field(default_factory=dict)
    metadata: dict[str, MetadataScalar] = field(default_factory=dict)
