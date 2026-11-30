"""Shared logging-axis types and coordinate contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


LoggingAxis = Literal["lifecycle_step", "optimizer_step", "environment_step"]


def parse_logging_axis(value: object) -> LoggingAxis:
    """Parse the one repository-wide W&B x-axis vocabulary.

    Args:
        value: YAML scalar expected to name one supported coordinate.

    Returns:
        The validated logging axis.

    Raises:
        ValueError: If ``value`` is not one of the three public axis names.
    """

    axis = str(value)
    if axis not in {"lifecycle_step", "optimizer_step", "environment_step"}:
        raise ValueError(
            "logging.x_axis must be 'lifecycle_step', 'optimizer_step', or 'environment_step'."
        )
    return axis  # type: ignore[return-value]


@dataclass(frozen=True)
class LoggingCoordinates:
    """All lifecycle coordinates attached to one metric or artifact event.

    ``environment_step`` is ``None`` for IL, where no simulator coordinate
    exists. RL offline updates legitimately use ``environment_step=0``.
    """

    lifecycle_step: int
    optimizer_step: int
    environment_step: int | None

    def __post_init__(self) -> None:
        """Reject negative coordinates before they reach a logger backend."""

        if self.lifecycle_step < 0 or self.optimizer_step < 0:
            raise ValueError("logging lifecycle_step and optimizer_step must be non-negative.")
        if self.environment_step is not None and self.environment_step < 0:
            raise ValueError("logging environment_step must be non-negative when present.")

    def as_mapping(self) -> dict[str, int | None]:
        """Return the stable three-coordinate payload, including IL ``None``."""

        return {
            "lifecycle_step": self.lifecycle_step,
            "optimizer_step": self.optimizer_step,
            "environment_step": self.environment_step,
        }


__all__ = ["LoggingAxis", "LoggingCoordinates", "parse_logging_axis"]
