"""Normalization utilities and their portable serialized state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypedDict, cast

import torch

from dp_modified.core.types import ActionBatch, ObsBatch


class TensorStatsState(TypedDict):
    """Serialized statistics for one arbitrary feature shape.

    All tensors retain their source dtype and feature shape; serialized
    tensors returned by :meth:`Normalizer.state_dict` are detached CPU copies.
    """

    mean: torch.Tensor
    std: torch.Tensor
    scale: torch.Tensor | None
    offset: torch.Tensor | None


class NormalizerState(TypedDict):
    """Versioned observation/action normalization state."""

    schema_version: Literal[1]
    obs_stats: Mapping[str, TensorStatsState]
    action_stats: TensorStatsState | None


@dataclass
class TensorStats:
    """Tensor normalization parameters.

    If `scale` and `offset` are provided, normalization follows the original
    Diffusion Policy linear normalizer: `x * scale + offset`. Otherwise it uses
    Gaussian mean/std normalization for smoke tests.
    """

    mean: torch.Tensor
    std: torch.Tensor
    scale: torch.Tensor | None = None
    offset: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Validate one in-memory statistics record before use."""

        _validate_stats(self, "normalizer stats")

    def normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Normalize a tensor with stored stats."""

        if self.scale is not None and self.offset is not None:
            return tensor * self.scale.to(tensor.device, tensor.dtype) + self.offset.to(tensor.device, tensor.dtype)
        return (tensor - self.mean.to(tensor.device, tensor.dtype)) / self.std.to(tensor.device, tensor.dtype).clamp_min(1e-6)

    def unnormalize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Unnormalize a tensor with stored stats."""

        if self.scale is not None and self.offset is not None:
            scale = self.scale.to(tensor.device, tensor.dtype).clamp_min(1e-6)
            return (tensor - self.offset.to(tensor.device, tensor.dtype)) / scale
        return tensor * self.std.to(tensor.device, tensor.dtype).clamp_min(1e-6) + self.mean.to(tensor.device, tensor.dtype)


class Normalizer:
    """Observation/action normalizer.

    Missing fields are treated as identity transforms. This keeps early smoke
    tests simple while allowing dataset-specific stats later.
    """

    def __init__(
        self,
        obs_stats: Mapping[str, TensorStats] | None = None,
        action_stats: TensorStats | None = None,
    ) -> None:
        if obs_stats is not None:
            for key, stats in obs_stats.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("Normalizer observation statistic keys must be non-empty strings.")
                if not isinstance(stats, TensorStats):
                    raise TypeError("Normalizer observation statistics must be TensorStats values.")
        if action_stats is not None and not isinstance(action_stats, TensorStats):
            raise TypeError("Normalizer action_stats must be TensorStats or None.")
        self.obs_stats = dict(obs_stats or {})
        self.action_stats = action_stats

    def state_dict(self) -> NormalizerState:
        """Return detached CPU clones of all stats, preserving dtype and shape.

        Returns:
            A schema-1 mapping with arbitrary feature-shaped ``mean``/``std``
            tensors, paired optional ``scale``/``offset`` tensors, and an
            explicit ``action_stats=None`` for an identity action transform.
        """

        return {
            "schema_version": 1,
            "obs_stats": {key: _stats_state(stats) for key, stats in self.obs_stats.items()},
            "action_stats": None if self.action_stats is None else _stats_state(self.action_stats),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Atomically replace stats after strict schema, dtype, shape, and value checks.

        Args:
            state: Serialized schema-1 normalizer mapping.  Every tensor may
                have any feature shape but must retain a valid numeric dtype;
                the complete parsed state is copied to CPU before replacement.

        Raises:
            ValueError: If the mapping is malformed, non-finite, has negative
                standard deviations, or has an unpaired scale/offset.
        """

        parsed = parse_normalizer_state(state)
        replacement = {
            key: _stats_from_state(stats, f"normalizer_state.obs_stats[{key!r}]")
            for key, stats in parsed["obs_stats"].items()
        }
        action = parsed["action_stats"]
        replacement_action = None if action is None else _stats_from_state(action, "normalizer_state.action_stats")
        # No mutation occurs until the entire source has been parsed and
        # materialized successfully.
        self.obs_stats = replacement
        self.action_stats = replacement_action

    def normalize_obs(self, obs: ObsBatch) -> ObsBatch:
        """Normalize observation fields when stats are available."""

        data: dict[str, torch.Tensor] = {}
        for key, tensor in obs.data.items():
            stats = self.obs_stats.get(key)
            data[key] = stats.normalize(tensor) if stats is not None else tensor
        return ObsBatch(data=data)

    def normalize_action(self, action: ActionBatch) -> ActionBatch:
        """Normalize actions when stats are available."""

        if self.action_stats is None:
            return action
        return ActionBatch(action=self.action_stats.normalize(action.action))

    def unnormalize_action_tensor(self, action: torch.Tensor) -> torch.Tensor:
        """Unnormalize an action tensor when stats are available."""

        if self.action_stats is None:
            return action
        return self.action_stats.unnormalize(action)

def parse_normalizer_state(value: object, field_name: str = "normalizer_state") -> NormalizerState:
    """Parse a complete normalizer state without mutating a target object.

    Args:
        value: Deserialized mapping containing schema-1 CPU/device-independent
            tensors with their original dtype and feature shapes.
        field_name: Error-path prefix used by nested checkpoint parsers.

    Returns:
        A validated typed mapping whose tensors are the source tensors; callers
        that install it should clone them, as :meth:`Normalizer.load_state_dict`
        does.

    Raises:
        ValueError: If any required key, tensor, shape/dtype relation, or
            finite-value constraint is invalid.
    """

    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping.")
    expected_keys = {"schema_version", "obs_stats", "action_stats"}
    if set(value) != expected_keys:
        missing = sorted(expected_keys - set(value))
        extra = sorted(set(value) - expected_keys)
        raise ValueError(f"{field_name} keys must be exact; missing={missing}, unexpected={extra}.")
    if value.get("schema_version") != 1:
        raise ValueError(f"{field_name}.schema_version must be 1.")
    raw_obs = value.get("obs_stats")
    if not isinstance(raw_obs, Mapping):
        raise ValueError(f"{field_name}.obs_stats must be a mapping.")
    obs_stats: dict[str, TensorStatsState] = {}
    for key, raw_stats in raw_obs.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{field_name}.obs_stats keys must be non-empty strings.")
        obs_stats[key] = _parse_stats(raw_stats, f"{field_name}.obs_stats[{key!r}]")
    raw_action = value.get("action_stats")
    action_stats = None if raw_action is None else _parse_stats(raw_action, f"{field_name}.action_stats")
    return {"schema_version": 1, "obs_stats": obs_stats, "action_stats": action_stats}


def _stats_state(stats: TensorStats) -> TensorStatsState:
    """Detach one validated in-memory statistics record to CPU."""

    return {
        "mean": _cpu_clone(stats.mean),
        "std": _cpu_clone(stats.std),
        "scale": None if stats.scale is None else _cpu_clone(stats.scale),
        "offset": None if stats.offset is None else _cpu_clone(stats.offset),
    }


def _stats_from_state(stats: TensorStatsState, field_name: str) -> TensorStats:
    """Materialize one parsed stats record as independent CPU tensors."""

    return TensorStats(
        mean=_cpu_clone(stats["mean"]),
        std=_cpu_clone(stats["std"]),
        scale=None if stats["scale"] is None else _cpu_clone(stats["scale"]),
        offset=None if stats["offset"] is None else _cpu_clone(stats["offset"]),
    )


def _parse_stats(value: object, field_name: str) -> TensorStatsState:
    """Parse and validate one serialized statistics record."""

    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping.")
    expected_keys = {"mean", "std", "scale", "offset"}
    if set(value) != expected_keys:
        missing = sorted(expected_keys - set(value))
        extra = sorted(set(value) - expected_keys)
        raise ValueError(f"{field_name} keys must be exact; missing={missing}, unexpected={extra}.")
    mean = value.get("mean")
    std = value.get("std")
    if not isinstance(mean, torch.Tensor) or not isinstance(std, torch.Tensor):
        raise ValueError(f"{field_name}.mean and std must be tensors.")
    if mean.shape != std.shape or mean.dtype != std.dtype:
        raise ValueError(f"{field_name}.mean/std must have identical shape and dtype.")
    scale = value.get("scale")
    offset = value.get("offset")
    if (scale is None) != (offset is None):
        raise ValueError(f"{field_name}.scale and offset must both be tensors or both be None.")
    if scale is not None and offset is not None:
        if not isinstance(scale, torch.Tensor) or not isinstance(offset, torch.Tensor):
            raise ValueError(f"{field_name}.scale and offset must be tensors or both be None.")
        if (
            scale.shape != mean.shape
            or offset.shape != mean.shape
            or scale.dtype != mean.dtype
            or offset.dtype != mean.dtype
        ):
            raise ValueError(f"{field_name}.mean/std/scale/offset must have identical shape and dtype.")
    parsed = {
        "mean": mean,
        "std": std,
        "scale": scale,
        "offset": offset,
    }
    _validate_stats(
        TensorStats(mean=mean, std=std, scale=scale, offset=offset),
        field_name,
        instantiate=False,
    )
    return cast(TensorStatsState, parsed)


def _validate_stats(stats: TensorStats, field_name: str, *, instantiate: bool = True) -> None:
    """Validate tensor values used by normalization without changing them."""

    del instantiate
    tensors = (stats.mean, stats.std)
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise ValueError(f"{field_name}.mean and std must be tensors.")
    if stats.mean.shape != stats.std.shape or stats.mean.dtype != stats.std.dtype:
        raise ValueError(f"{field_name}.mean/std must have identical shape and dtype.")
    if not bool(torch.isfinite(stats.mean).all().item()) or not bool(torch.isfinite(stats.std).all().item()):
        raise ValueError(f"{field_name}.mean/std must be finite.")
    if bool((stats.std < 0).any().item()):
        raise ValueError(f"{field_name}.std must be non-negative.")
    if (stats.scale is None) != (stats.offset is None):
        raise ValueError(f"{field_name}.scale and offset must both be tensors or both be None.")
    if stats.scale is not None and stats.offset is not None:
        if (
            stats.scale.shape != stats.mean.shape
            or stats.offset.shape != stats.mean.shape
            or stats.scale.dtype != stats.mean.dtype
            or stats.offset.dtype != stats.mean.dtype
        ):
            raise ValueError(f"{field_name}.mean/std/scale/offset must have identical shape and dtype.")
        if not bool(torch.isfinite(stats.scale).all().item()) or not bool(torch.isfinite(stats.offset).all().item()):
            raise ValueError(f"{field_name}.scale/offset must be finite.")


def _cpu_clone(tensor: torch.Tensor) -> torch.Tensor:
    """Return an independent detached CPU tensor clone."""

    return tensor.detach().cpu().clone()


__all__ = ["Normalizer", "NormalizerState", "TensorStats", "TensorStatsState", "parse_normalizer_state"]
