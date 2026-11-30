"""Target-network and parameter ownership helpers."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import TypeVar

import torch
from torch import nn

ModuleT = TypeVar("ModuleT", bound=nn.Module)


def frozen_copy(module: ModuleT) -> ModuleT:
    """Deep-copy a module into eval mode with gradients disabled."""

    result = copy.deepcopy(module)
    result.eval()
    result.requires_grad_(False)
    return result


def soft_update_module(target: nn.Module, live: nn.Module, *, tau: float) -> None:
    """Soft-update matching module parameters and buffers.

    Args:
        target: Frozen target module updated in place.
        live: Live module with matching state keys, shapes, and dtypes.
        tau: Update coefficient in ``(0, 1]``.

    Raises:
        ValueError: If ``tau`` or the module state contracts are invalid.
    """

    if not isinstance(tau, (float, int)) or isinstance(tau, bool) or not 0.0 < float(tau) <= 1.0:
        raise ValueError(f"tau must satisfy 0 < tau <= 1, got {tau!r}.")
    target_state = target.state_dict()
    live_state = live.state_dict()
    if set(target_state) != set(live_state):
        raise ValueError("target/live state keys do not match.")
    for key in target_state:
        if target_state[key].shape != live_state[key].shape or target_state[key].dtype != live_state[key].dtype:
            raise ValueError(f"target/live state mismatch at {key!r}.")
    with torch.no_grad():
        for key, target_value in target_state.items():
            live_value = live_state[key]
            if target_value.is_floating_point() or target_value.is_complex():
                target_value.mul_(1.0 - float(tau)).add_(live_value, alpha=float(tau))
            else:
                target_value.copy_(live_value)
    target.eval()
    target.requires_grad_(False)


def assert_disjoint_parameter_sets(groups: Mapping[str, Iterable[nn.Parameter]]) -> None:
    """Reject parameter identity overlap between named optimizer groups."""

    owners: dict[int, str] = {}
    for group_name, parameters in groups.items():
        for parameter in parameters:
            identity = id(parameter)
            previous = owners.get(identity)
            if previous is not None:
                raise ValueError(f"parameter is owned by both {previous!r} and {group_name!r}.")
            owners[identity] = group_name


__all__ = ["assert_disjoint_parameter_sets", "frozen_copy", "soft_update_module"]
