"""Observation encoder interface."""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Literal

from dp_modified.core.horizon import Horizon
from dp_modified.core.types import Condition, ObsBatch


EncoderAugmentationMode = Literal["module", "deterministic"]


class ObservationEncoder(nn.Module):
    """Encode observation history into a backbone-ready condition."""

    def forward(
        self,
        obs: ObsBatch,
        horizon: Horizon,
        *,
        generator: torch.Generator | None = None,
        augmentation_mode: EncoderAugmentationMode = "module",
    ) -> Condition:
        """Encode observations with an optional RNG and crop-mode override.

        Args:
            obs: Observation fields with batch/time-leading tensors.
            horizon: Policy horizon selecting the leading observation frames.
            generator: Optional caller-owned generator for module-mode
                stochastic augmentation.
            augmentation_mode: ``"module"`` preserves the encoder's normal
                train/eval behavior; ``"deterministic"`` requests stable
                center-crop behavior from encoders that support it.

        Returns:
            A backbone-ready :class:`Condition`.
        """

        if augmentation_mode not in {"module", "deterministic"}:
            raise ValueError(f"Unknown encoder augmentation_mode {augmentation_mode!r}.")

        raise NotImplementedError
