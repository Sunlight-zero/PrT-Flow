"""SAC-Flow sequence tensor contract and shared online cumulative fields."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from dp_modified.core.numpy_types import NumpyArray


class SACFlowReplay(Protocol):
    """Method-private replay capability shared by both SAC-Flow lifecycles."""

    def add_transition(
        self,
        *,
        observation: NumpyArray,
        action: NumpyArray,
        reward: float,
        mask: float,
        terminal: float,
        next_observation: NumpyArray,
        trajectory_id: int = 0,
    ) -> int:
        """Append one canonical transition and return its storage coordinate."""

        ...

    def can_sample(self, batch_size: int) -> bool:
        """Return whether a positive batch can currently be sampled."""

        ...

    def sample(self, *, batch_size: int | None = None) -> "SACFlowSequenceBatch":
        """Sample one SAC-Flow sequence batch."""

        ...

    def state_dict(self) -> Mapping[str, object]:
        """Return checkpoint metadata without embedding replay arrays."""

        ...

    def load_state_dict(
        self,
        state: Mapping[str, object],
        artifacts: Mapping[str, Path] | None = None,
    ) -> None:
        """Restore metadata and externally stored replay arrays."""

        ...

    def artifact_paths(self) -> Mapping[str, Path]:
        """Return replay files that must accompany a full checkpoint."""

        ...

    def close(self) -> None:
        """Flush and release every writable replay mapping owned by this instance."""

        ...



@dataclass(frozen=True)
class SACFlowSequenceBatch:
    """One sampled H-step SAC-Flow batch.

    Tensor fields are float32. ``observations`` is ``(B,D)``, all sequence
    fields are ``(B,H,*)``, and scalar sequence fields are ``(B,H)``.  The
    window is allowed to cross source terminal markers; ``valid`` is the
    author mask used only where the loss explicitly consumes it.
    """

    observations: torch.Tensor
    full_observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    masks: torch.Tensor
    terminals: torch.Tensor
    valid: torch.Tensor
    next_observations: torch.Tensor
    next_actions: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the complete tensor contract at the learner boundary."""

        tensors = {
            "observations": self.observations,
            "full_observations": self.full_observations,
            "actions": self.actions,
            "rewards": self.rewards,
            "masks": self.masks,
            "terminals": self.terminals,
            "valid": self.valid,
            "next_observations": self.next_observations,
            "next_actions": self.next_actions,
        }
        for name, value in tensors.items():
            if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
                raise ValueError(f"SAC-Flow sequence field {name!r} must be a float32 tensor.")
        if self.observations.ndim != 2:
            raise ValueError(f"observations must have shape (B,D), got {tuple(self.observations.shape)}.")
        batch, obs_dim = self.observations.shape
        if self.full_observations.ndim != 3 or self.full_observations.shape[:2] != (batch, self.horizon):
            raise ValueError("full_observations must have shape (B,H,D).")
        if self.full_observations.shape[-1] != obs_dim:
            raise ValueError("observations and full_observations feature widths differ.")
        for name, value in (("actions", self.actions), ("next_observations", self.next_observations), ("next_actions", self.next_actions)):
            if value.ndim != 3 or value.shape[0] != batch or value.shape[1] != self.horizon:
                raise ValueError(f"{name} must have shape (B,H,D), got {tuple(value.shape)}.")
        for name, value in (("rewards", self.rewards), ("masks", self.masks), ("terminals", self.terminals), ("valid", self.valid)):
            if value.ndim != 2 or value.shape != (batch, self.horizon):
                raise ValueError(f"{name} must have shape (B,H), got {tuple(value.shape)}.")

    @property
    def horizon(self) -> int:
        """Return the sampled action horizon ``H``."""

        return int(self.actions.shape[1])

    @property
    def batch_size(self) -> int:
        """Return the sampled batch size ``B``."""

        return int(self.actions.shape[0])

    def to(self, device: torch.device | str) -> "SACFlowSequenceBatch":
        """Move every batch field to ``device`` while preserving the contract."""

        return SACFlowSequenceBatch(
            *(value.to(device) for value in (
                self.observations,
                self.full_observations,
                self.actions,
                self.rewards,
                self.masks,
                self.terminals,
                self.valid,
                self.next_observations,
                self.next_actions,
            ))
        )



def _concatenate_batches(batches: list[SACFlowSequenceBatch]) -> SACFlowSequenceBatch:
    """Concatenate compatible source/online batches along ``B``."""

    if not batches:
        raise ValueError("cannot concatenate an empty SAC-Flow batch list.")
    fields = (
        "observations",
        "full_observations",
        "actions",
        "rewards",
        "masks",
        "terminals",
        "valid",
        "next_observations",
        "next_actions",
    )
    values = [torch.cat([getattr(batch, field) for batch in batches], dim=0) for field in fields]
    return SACFlowSequenceBatch(*values)



def _cumulative_fields(
    raw_rewards: NumpyArray,
    raw_masks: NumpyArray,
    raw_terminals: NumpyArray,
    discount: float,
) -> tuple[NumpyArray, NumpyArray, NumpyArray, NumpyArray]:
    """Build cumulative reward/mask/terminal/valid arrays for ``(B,H)`` inputs."""

    batch_size, horizon = raw_rewards.shape
    rewards = np.zeros((batch_size, horizon), dtype=np.float32)
    masks = np.ones((batch_size, horizon), dtype=np.float32)
    terminals = np.zeros((batch_size, horizon), dtype=np.float32)
    valid = np.ones((batch_size, horizon), dtype=np.float32)
    rewards[:, 0] = raw_rewards[:, 0]
    masks[:, 0] = raw_masks[:, 0]
    terminals[:, 0] = raw_terminals[:, 0]
    for index in range(1, horizon):
        rewards[:, index] = rewards[:, index - 1] + raw_rewards[:, index] * float(discount**index)
        masks[:, index] = np.minimum(masks[:, index - 1], raw_masks[:, index])
        terminals[:, index] = np.maximum(terminals[:, index - 1], raw_terminals[:, index])
        valid[:, index] = 1.0 - terminals[:, index - 1]
    return rewards, masks, terminals, valid
