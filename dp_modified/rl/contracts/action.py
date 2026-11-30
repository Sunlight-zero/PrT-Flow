"""Algorithm-neutral bounded action specification capabilities."""

from __future__ import annotations

from typing import Protocol

import torch


class ActionBounds(Protocol):
    """Lower and upper Tensor bounds consumed by bounded RL policies."""

    low: torch.Tensor
    high: torch.Tensor


class BoundedActionSpec(Protocol):
    """Flat bounded action-spec surface shared by RL composition and algorithms."""

    shape: torch.Size
    space: ActionBounds

    def to(self, device: torch.device) -> BoundedActionSpec:
        """Return the spec with Tensor bounds placed on ``device``."""

        ...


__all__ = ["ActionBounds", "BoundedActionSpec"]
