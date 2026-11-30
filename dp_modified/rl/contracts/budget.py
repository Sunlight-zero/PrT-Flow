"""Explicit finite collection scope and owned algorithm unit validation."""

from dataclasses import dataclass
from typing import Literal

BudgetUnit = Literal["primitive_steps", "decisions", "nominal_primitive_steps"]


@dataclass(frozen=True)
class CollectionBudget:
    """Finite amount in one declared unit; actual primitive usage is separate."""

    amount: int
    unit: BudgetUnit

    def require_unit(self, expected: BudgetUnit) -> None:
        """Validate the unit at the algorithm-owned construction boundary.

        Args:
            expected: Unit consumed by this algorithm's existing collection flow.
        Returns:
            None when the declared unit matches, without converting the amount.
        """
        if self.unit != expected:
            raise ValueError(f"collection budget requires {expected!r}, got {self.unit!r}.")
