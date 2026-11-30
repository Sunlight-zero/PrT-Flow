"""Fake encoders used by tests."""

from __future__ import annotations

import torch

from dp_modified.core.horizon import Horizon
from dp_modified.core.types import Condition, ObsBatch
from dp_modified.encoders.base import EncoderAugmentationMode, ObservationEncoder


class FlattenObsEncoder(ObservationEncoder):
    """Select the leading observation steps and flatten them without parameters.

    The encoder maps selected float tensors ``(B,T_o,...)`` to a
    ``Condition.global_cond`` tensor ``(B,T_o*sum(feature_sizes))``.  It owns
    no trainable state, so extracting an Actor backbone cannot change the
    condition semantics used by the portable SAC-Flow artifact.
    """

    def __init__(self, keys: list[str]) -> None:
        super().__init__()
        self.keys = tuple(keys)

    def forward(
        self,
        obs: ObsBatch,
        horizon: Horizon,
        *,
        generator: torch.Generator | None = None,
        augmentation_mode: EncoderAugmentationMode = "module",
    ) -> Condition:
        """Encode observations as a single global condition vector.

        Args:
            obs: Observation tensors keyed by task field name. Each selected
                tensor has shape ``(B,T,... )`` and is expected to be
                float-compatible.
            horizon: Horizon providing the number of leading observation steps
                to retain.
            generator: Optional caller-owned RNG. This deterministic encoder
                does not consume it.
            augmentation_mode: Accepted for the shared encoder contract and
                ignored because this encoder has no augmentation.

        Returns:
            A :class:`Condition` whose ``global_cond`` is float-compatible and
            shaped ``(B,T_o*sum(feature_sizes))``.
        """

        del generator, augmentation_mode
        features: list[torch.Tensor] = []
        for key in self.keys:
            if key not in obs.data:
                raise KeyError(f"Missing observation key {key!r}.")
            tensor = obs.data[key][:, : horizon.obs_steps]
            features.append(tensor.reshape(tensor.shape[0], -1))
        global_cond = torch.cat(features, dim=-1)
        return Condition(global_cond=global_cond)
