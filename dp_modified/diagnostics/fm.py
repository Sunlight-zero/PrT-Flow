"""Detached sufficient statistics of actual production FM supervision."""

from __future__ import annotations

import torch
from dp_modified.diagnostics.registry import PRODUCTION_CATALOGUE
from dp_modified.diagnostics.types import MetricDefinition


def residual_bucket_metrics(prediction: torch.Tensor, target: torch.Tensor, time: torch.Tensor) -> dict[str, torch.Tensor]:
    """Summarize actual float residuals without sampling or altering their graph.

    Args: prediction/target: Matching float (B,Tp,Da) production tensors.
        time: Actual float (B,) production supervision time in [0,1].
    Returns: Detached scalar squared sums/counts by time, horizon and dimension;
        four time bins partition every element, with time=1 in the final bin.
    """
    if prediction.ndim != 3 or prediction.shape != target.shape or time.shape != (prediction.shape[0],):
        raise ValueError("FM bucket inputs require (B,Tp,Da) and (B,)")
    residual = (prediction.detach() - target.detach()).square()
    bins = torch.bucketize(time.detach(), time.new_tensor([.25, .5, .75]), right=True)
    metrics: dict[str, torch.Tensor] = {}
    for index in range(4):
        selected = residual[bins == index]
        metrics[f"diagnostics/fm/time/{index}/squared_sum"] = selected.sum()
        metrics[f"diagnostics/fm/time/{index}/count"] = residual.new_tensor(selected.numel())
    for axis, name in ((1, "horizon"), (2, "dimension")):
        for index in range(residual.shape[axis]):
            selected = residual.select(axis, index)
            metrics[f"diagnostics/fm/{name}/{index}/squared_sum"] = selected.sum()
            metrics[f"diagnostics/fm/{name}/{index}/count"] = residual.new_tensor(selected.numel())
    PRODUCTION_CATALOGUE.register(MetricDefinition(key, "count" if key.endswith("count") else "normalized_residual_squared", "production_supervision", "residual_element", "sum", "actual residual element count", "sum of actual detached production residual squared; paired count reconstructs loss") for key in metrics)
    return metrics
