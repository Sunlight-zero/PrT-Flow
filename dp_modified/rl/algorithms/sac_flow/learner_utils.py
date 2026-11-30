"""Numerically neutral helpers shared by SAC-Flow learner variants."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch
from torch import nn


def gradient_norm(parameters: Iterable[nn.Parameter], *, device: torch.device) -> torch.Tensor:
    """Return a device-resident global L2 gradient norm."""

    squared_norms: list[torch.Tensor] = []
    for parameter in parameters:
        if parameter.grad is not None:
            squared_norms.append(parameter.grad.detach().float().pow(2).sum())
    if not squared_norms:
        return torch.zeros((), dtype=torch.float32, device=device)
    return torch.stack(squared_norms).sum().sqrt()


@contextmanager
def parameters_frozen(module: nn.Module) -> Iterator[None]:
    """Treat module parameters as constants while preserving input gradients."""

    parameters = tuple(module.parameters())
    original = tuple(parameter.requires_grad for parameter in parameters)
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in zip(parameters, original, strict=True):
            parameter.requires_grad_(requires_grad)


__all__ = ["gradient_norm", "parameters_frozen"]
