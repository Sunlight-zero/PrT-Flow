"""Horizon definitions for Diffusion Policy style receding-horizon control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Horizon:
    """Future-action horizon shared by datasets, policies, and processes.

    Attributes:
        obs_steps: Observation horizon `To`.
        pred_steps: Action prediction horizon `Tp`.
        action_steps: Action execution horizon `Ta`.
        latency_steps: Action target starts at `t + latency_steps`.
        action_alignment: Explicit repository-wide time alignment contract.
    """

    obs_steps: int
    pred_steps: int
    action_steps: int
    latency_steps: int
    action_alignment: Literal["future"]

    def __post_init__(self) -> None:
        """Validate horizon values."""

        if self.obs_steps <= 0:
            raise ValueError(f"obs_steps must be positive, got {self.obs_steps}.")
        if self.pred_steps <= 0:
            raise ValueError(f"pred_steps must be positive, got {self.pred_steps}.")
        if self.action_steps <= 0:
            raise ValueError(f"action_steps must be positive, got {self.action_steps}.")
        if self.action_steps > self.pred_steps:
            raise ValueError(
                f"action_steps must be <= pred_steps, got {self.action_steps} > {self.pred_steps}."
            )
        if self.latency_steps < 0:
            raise ValueError(f"latency_steps must be non-negative, got {self.latency_steps}.")
        if self.action_alignment != "future":
            raise ValueError(
                "Only action_alignment='future' is supported; observation-aligned "
                "horizons are incompatible with the current runtime contract."
            )
