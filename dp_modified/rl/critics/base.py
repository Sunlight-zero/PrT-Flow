"""Task-neutral critic contracts and condition feature adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import prod
from typing import Literal, Protocol, TypeVar, Generic

import torch
from torch import nn

from dp_modified.core.specs import ModelSpec
from dp_modified.core.types import Condition, ObsBatch
from dp_modified.policy.visuomotor_policy import VisuomotorPolicy


@dataclass(frozen=True)
class StateCriticInput:
    """Input to a state-only critic."""

    condition: Condition


@dataclass(frozen=True)
class ActionCriticInput:
    """Input to an action critic.

    ``action`` is normalized float data with shape ``(B, Ta, Da)``.
    """

    condition: Condition
    action: torch.Tensor


@dataclass(frozen=True)
class StateCriticOutput:
    """State critic values with shape ``(K, B)``."""

    values: torch.Tensor


@dataclass(frozen=True)
class ActionCriticOutput:
    """Action critic values with shape ``(K, B)``."""

    values: torch.Tensor


CriticInput = StateCriticInput | ActionCriticInput
CriticOutput = StateCriticOutput | ActionCriticOutput

InputT = TypeVar("InputT", bound=CriticInput)
OutputT_co = TypeVar("OutputT_co", bound=CriticOutput, covariant=True)


class Critic(nn.Module, Generic[InputT, OutputT_co], ABC):
    """Base class for critics receiving structured condition/action inputs."""

    @abstractmethod
    def forward(self, inputs: InputT) -> OutputT_co:
        """Evaluate the critic and return a typed ``(K,B)`` value ensemble."""


class StateCritic(Critic[StateCriticInput, StateCriticOutput], ABC):
    """Abstract state-only critic specialization."""


class ActionCritic(Critic[ActionCriticInput, ActionCriticOutput], ABC):
    """Abstract action-conditioned critic specialization."""


CriticVariant = StateCritic | ActionCritic


@dataclass(frozen=True)
class ConditionFieldSpec:
    """One condition tensor field and its non-batch shape."""

    name: Literal["global_cond", "sequence_cond", "tokens"]
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate the field name and positive non-batch dimensions."""

        if self.name not in {"global_cond", "sequence_cond", "tokens"}:
            raise ValueError(f"unsupported condition field {self.name!r}.")
        if not self.shape or any(not isinstance(value, int) or value <= 0 for value in self.shape):
            raise ValueError(f"condition field {self.name!r} requires positive shape dimensions.")


class ConditionFeatureAdapter(Protocol):
    """Convert a policy condition into a flat floating feature matrix."""

    @property
    def output_dim(self) -> int:
        """Return the flattened feature width."""

    def __call__(self, condition: Condition) -> torch.Tensor:
        """Return finite features with shape ``(B, output_dim)``."""


class FlattenConditionFeatures:
    """Flatten selected condition fields in declared order and concatenate them."""

    def __init__(self, fields: tuple[ConditionFieldSpec, ...]) -> None:
        """Create an adapter from a non-empty ordered field specification.

        Args:
            fields: Ordered condition fields. Each tensor is expected to have
                shape ``(B, *field.shape)`` and the same batch/device/dtype.
        """

        if not fields:
            raise ValueError("condition feature adapter requires at least one field.")
        self.fields = tuple(fields)
        self._output_dim = sum(prod(field.shape) for field in self.fields)

    @property
    def output_dim(self) -> int:
        """Return the concatenated flattened width."""

        return self._output_dim

    def __call__(self, condition: Condition) -> torch.Tensor:
        """Flatten and concatenate condition fields into ``(B,Dc)``.

        Args:
            condition: Condition whose selected tensor fields are finite and
                floating point with the exact declared shapes.

        Returns:
            A floating tensor with shape ``(B, output_dim)``.

        Raises:
            ValueError: If a field is absent, malformed, mismatched, or
                non-finite.
        """

        values: list[torch.Tensor] = []
        batch: int | None = None
        device: torch.device | None = None
        dtype: torch.dtype | None = None
        for field in self.fields:
            value = getattr(condition, field.name)
            if value is None:
                raise ValueError(f"condition is missing required field {field.name!r}.")
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"condition field {field.name!r} must be a tensor.")
            if not value.is_floating_point() or not bool(torch.isfinite(value).all().item()):
                raise ValueError(f"condition field {field.name!r} must be finite floating point.")
            if value.ndim != len(field.shape) + 1 or tuple(value.shape[1:]) != field.shape:
                raise ValueError(
                    f"condition field {field.name!r} must have shape (B,{','.join(map(str, field.shape))}), "
                    f"got {tuple(value.shape)}."
                )
            if batch is None:
                batch, device, dtype = int(value.shape[0]), value.device, value.dtype
            elif value.shape[0] != batch or value.device != device or value.dtype != dtype:
                raise ValueError("condition fields must share batch size, device, and dtype.")
            values.append(value.reshape(value.shape[0], -1))
        return torch.cat(values, dim=1)


def probe_condition_spec(
    policy: VisuomotorPolicy,
    model_spec: ModelSpec,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[ConditionFieldSpec, ...]:
    """Probe available tensor condition fields without consuming training data/RNG.

    Args:
        policy: Canonical policy whose encoder is probed.
        model_spec: Observation shapes used to build a zero batch.
        device: Device for the batch and local generator.
        generator: Optional caller-provided local generator. If omitted, a
            private generator seeded to zero is created.

    Returns:
        Ordered specs in the stable order ``global_cond``, ``sequence_cond``,
        ``tokens`` for non-``None`` tensor outputs.

    Raises:
        ValueError: If the probe has no tensor condition fields or returns
            malformed/non-finite data.
    """

    local_generator = generator
    if local_generator is None:
        local_generator = torch.Generator(device=device)
        local_generator.manual_seed(0)
    observations = ObsBatch(
        data={
            key: torch.zeros((2, policy.horizon.obs_steps, *field.shape), dtype=torch.float32, device=device)
            for key, field in model_spec.observation.fields.items()
        }
    )
    with torch.no_grad():
        condition = policy.encode_condition(
            observations,
            generator=local_generator,
            augmentation_mode="deterministic",
        )
    specs: list[ConditionFieldSpec] = []
    for name in ("global_cond", "sequence_cond", "tokens"):
        value = getattr(condition, name)
        if value is None:
            continue
        if not isinstance(value, torch.Tensor) or value.ndim < 2:
            raise ValueError(f"condition field {name!r} must be a tensor with a batch dimension.")
        if value.shape[0] != 2 or not value.is_floating_point() or not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"condition field {name!r} probe output is invalid.")
        specs.append(ConditionFieldSpec(name=name, shape=tuple(int(v) for v in value.shape[1:])))
    if not specs:
        raise ValueError("policy encoder produced no supported tensor condition fields.")
    return tuple(specs)


__all__ = [
    "ActionCritic",
    "ActionCriticInput",
    "ActionCriticOutput",
    "ConditionFeatureAdapter",
    "ConditionFieldSpec",
    "Critic",
    "CriticInput",
    "CriticOutput",
    "CriticVariant",
    "FlattenConditionFeatures",
    "StateCritic",
    "StateCriticInput",
    "StateCriticOutput",
    "probe_condition_spec",
]
