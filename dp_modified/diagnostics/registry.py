"""Explicit metric catalogue and family factories, with definition conflicts rejected."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Protocol

from dp_modified.core.registry import Registry
from dp_modified.diagnostics.types import ActionSemantics, DiagnosticThresholds, FamilyEpisodeResult, InitialStateRecord, MetricDefinition, PrimitiveStepRecord
from dp_modified.diagnostics.production_catalogue import CORE_DEFINITIONS, action_delta_definitions, temporal_definitions

class EpisodeFamilyAccumulator(Protocol):
    """Single episode owner; factories and scheduler depend only on these methods."""

    def reset(self, initial: InitialStateRecord) -> None:
        """Start initial's episode without environment writes; return None."""
        ...

    def observe(self, record: PrimitiveStepRecord) -> None:
        """Consume one executed typed primitive; return None."""
        ...

    def finalize_episode(self) -> FamilyEpisodeResult:
        """Return immutable record/definitions/raw samples for cross-episode reduction."""
        ...

FamilyFactory = Callable[[ActionSemantics, DiagnosticThresholds], EpisodeFamilyAccumulator]
FAMILY_REGISTRY: Registry[FamilyFactory] = Registry("diagnostic family")


class MetricCatalogue:
    """Idempotent identical registrations; conflicting mathematics fails immediately."""

    def __init__(self) -> None:
        """Create empty explicit definition catalogue; return None."""
        self._definitions: dict[str, MetricDefinition] = {}

    def register(self, definitions: Iterable[MetricDefinition]) -> None:
        """Register definitions; reject same-key conflicts; return None."""
        for definition in definitions:
            previous = self._definitions.get(definition.key)
            if previous is not None and previous != definition:
                raise ValueError(f"conflicting metric definition: {definition.key}")
            self._definitions[definition.key] = definition

    def definitions(self) -> tuple[MetricDefinition, ...]:
        """Return deterministic key-ordered immutable definition snapshot."""
        return tuple(self._definitions[key] for key in sorted(self._definitions))


PRODUCTION_CATALOGUE = MetricCatalogue()
PRODUCTION_CATALOGUE.register(CORE_DEFINITIONS)
PRODUCTION_CATALOGUE.register(action_delta_definitions())
PRODUCTION_CATALOGUE.register(temporal_definitions("val"))
PRODUCTION_CATALOGUE.register(temporal_definitions("eval"))
