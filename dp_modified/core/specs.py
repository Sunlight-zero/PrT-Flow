"""Task-provided model input and action specifications."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast


@dataclass(frozen=True)
class ObservationField:
    """One observation tensor field excluding batch and time dimensions."""

    shape: tuple[int, ...]
    modality: Literal["rgb", "low_dim"]


@dataclass(frozen=True)
class ObservationSpec:
    """Named observation fields consumed by a policy."""

    fields: dict[str, ObservationField]


@dataclass(frozen=True)
class ModelSpec:
    """Task-owned model contract used by generic component factories."""

    observation: ObservationSpec
    action_dim: int


@dataclass(frozen=True)
class RobomimicShapeMeta:
    """Typed Robomimic observation and action shape contract."""

    observation: ObservationSpec
    action_shape: tuple[int, ...]

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> RobomimicShapeMeta:
        """Parse the YAML-compatible Robomimic ``shape_meta`` mapping.

        Args:
            value: Mapping with ``obs.<key>.shape/type`` and ``action.shape``.

        Returns:
            Named observation fields and action shape used by task/model code.
        """

        raw_obs = value.get("obs")
        raw_action = value.get("action")
        if not isinstance(raw_obs, Mapping) or not isinstance(raw_action, Mapping):
            raise ValueError("shape_meta requires mapping-valued 'obs' and 'action' fields.")

        fields: dict[str, ObservationField] = {}
        for raw_key, raw_field in raw_obs.items():
            if not isinstance(raw_key, str) or not isinstance(raw_field, Mapping):
                raise ValueError("shape_meta.obs must map string keys to field mappings.")
            modality = raw_field.get("type", "low_dim")
            if modality not in {"rgb", "low_dim"}:
                raise ValueError(f"Unsupported observation modality {modality!r}.")
            fields[raw_key] = ObservationField(
                shape=_shape_tuple(raw_field.get("shape"), f"shape_meta.obs.{raw_key}.shape"),
                modality=cast(Literal["rgb", "low_dim"], modality),
            )

        action_shape = _shape_tuple(raw_action.get("shape"), "shape_meta.action.shape")
        if not action_shape:
            raise ValueError("shape_meta.action.shape must contain at least one dimension.")
        return cls(observation=ObservationSpec(fields=fields), action_shape=action_shape)

    def to_mapping(self) -> dict[str, object]:
        """Return the third-party ``obs``/``action`` mapping expected by Robomimic."""

        obs: dict[str, object] = {
            key: {"shape": list(field.shape), "type": field.modality}
            for key, field in self.observation.fields.items()
        }
        return {"obs": obs, "action": {"shape": list(self.action_shape)}}


def _shape_tuple(value: object, label: str) -> tuple[int, ...]:
    """Convert one YAML shape sequence into an integer tuple."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of integers.")
    result: list[int] = []
    for dimension in value:
        if not isinstance(dimension, int):
            raise ValueError(f"{label} must contain only integers.")
        result.append(dimension)
    return tuple(result)
