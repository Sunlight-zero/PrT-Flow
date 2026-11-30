"""Low-dimensional sequence windows for Robomimic HDF5 datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import re

import h5py

import numpy as np
import torch
from torch.utils.data import Dataset

from dp_modified.core.types import BatchDict


@dataclass(frozen=True)
class RobomimicHdf5LowdimDatasetOptions:
    """Official HDF5 lowdim sequence and deterministic demo-split options."""

    dataset_path: Path
    low_dim_keys: tuple[str, ...]
    observation_steps: int
    prediction_horizon: int
    split: str
    val_ratio: float = 0.1
    seed: int = 0
    max_samples: int | None = None

    def __post_init__(self) -> None:
        """Reject empty keys, invalid horizons, split, and bounds."""

        if not self.low_dim_keys or len(set(self.low_dim_keys)) != len(self.low_dim_keys):
            raise ValueError("Robomimic HDF5 low_dim_keys must be non-empty and unique.")
        if self.observation_steps <= 0 or self.prediction_horizon <= 0:
            raise ValueError("Robomimic HDF5 horizons must be positive.")
        if self.split not in {"train", "val"}:
            raise ValueError("Robomimic HDF5 split must be 'train' or 'val'.")
        if not 0.0 <= self.val_ratio < 1.0:
            raise ValueError("Robomimic HDF5 val_ratio must be in [0,1).")
        if self.seed < 0 or (self.max_samples is not None and self.max_samples <= 0):
            raise ValueError("Robomimic HDF5 seed/sample limit is invalid.")


class RobomimicHdf5LowdimSequenceDataset(Dataset[BatchDict]):
    """Lazy official HDF5 windows with concatenated state and raw actions.

    Samples contain float32 ``obs['state']=(To,D)`` and
    ``action=(Tp,Da)`` with positive source-derived controller width Da.
    Observation history is edge-padded within one demo;
    action targets are complete and never cross a demo boundary.
    """

    def __init__(self, options: RobomimicHdf5LowdimDatasetOptions) -> None:
        """Infer fixed HDF5 shapes and build a demo-local window index.

        Args:
            options: HDF5 source, ordered observation keys, split and horizons.

        Returns:
            None. Samples expose finite float32 state ``(To,D)`` and action
            ``(Tp,Da)``; all demos must share the same positive action width.
        """

        self.options = options
        self.dataset_path = _require_file(options.dataset_path, "HDF5 dataset")
        self._file: h5py.File | None = None
        with h5py.File(self.dataset_path, "r") as dataset:
            if "data" not in dataset:
                raise ValueError("Robomimic HDF5 dataset is missing the 'data' group.")
            data = dataset["data"]
            demo_names = sorted(data.keys(), key=_demo_sort_key)
            if not demo_names:
                raise ValueError("Robomimic HDF5 dataset has no demonstrations.")
            first_actions = data[demo_names[0]].get("actions")
            if first_actions is None or len(first_actions.shape) != 2 or first_actions.shape[1] <= 0:
                raise ValueError("Robomimic HDF5 actions must have shape (N,Da), Da>0.")
            self.action_dim = int(first_actions.shape[1])
            self.field_shapes: dict[str, tuple[int, ...]] = {}
            demo_lengths: dict[str, int] = {}
            for demo_name in demo_names:
                demo = data[demo_name]
                if "obs" not in demo or "actions" not in demo:
                    raise ValueError(f"Robomimic demo {demo_name!r} is missing obs/actions.")
                actions = demo["actions"]
                if len(actions.shape) != 2 or actions.shape[1] != self.action_dim:
                    raise ValueError(f"Robomimic demo {demo_name!r} actions must have shape (N,{self.action_dim}).")
                length = int(actions.shape[0])
                demo_lengths[demo_name] = length
                for key in options.low_dim_keys:
                    path = f"obs/{key}"
                    if path not in demo:
                        raise ValueError(f"Robomimic demo {demo_name!r} is missing {path!r}.")
                    field = demo[path]
                    if int(field.shape[0]) != length or len(field.shape) < 2:
                        raise ValueError(f"Robomimic demo {demo_name!r} field {key!r} is not transition-aligned.")
                    shape = tuple(int(value) for value in field.shape[1:])
                    previous = self.field_shapes.setdefault(key, shape)
                    if previous != shape:
                        raise ValueError(f"Robomimic lowdim field {key!r} shape differs across demos.")
        selected = _split_demo_names(demo_names, options.val_ratio, options.seed, options.split)
        self.demo_names = tuple(selected)
        self.demo_lengths = demo_lengths
        self.state_dim = sum(int(np.prod(self.field_shapes[key])) for key in options.low_dim_keys)
        self.indices: list[tuple[str, int]] = []
        for demo_name in self.demo_names:
            last_start = demo_lengths[demo_name] - options.prediction_horizon
            if last_start >= 0:
                self.indices.extend((demo_name, start) for start in range(last_start + 1))
        if options.max_samples is not None:
            self.indices = self.indices[: options.max_samples]
        if not self.indices:
            raise ValueError(f"Robomimic HDF5 {options.split} split has no complete action windows.")

    def __len__(self) -> int:
        """Return the number of selected demo-local windows."""

        return len(self.indices)

    def __getitem__(self, index: int) -> BatchDict:
        """Read one window lazily and return canonical float32 tensors."""

        demo_name, start = self.indices[index]
        demo = self._handle()[f"data/{demo_name}"]
        obs_start = max(0, start - self.options.observation_steps + 1)
        states = self._read_states(demo, slice(obs_start, start + 1))
        missing = self.options.observation_steps - states.shape[0]
        if missing > 0:
            first = self._read_states(demo, slice(0, 1))
            states = np.concatenate((np.repeat(first, missing, axis=0), states), axis=0)
        actions = np.asarray(
            demo["actions"][start : start + self.options.prediction_horizon], dtype=np.float32
        )
        if states.shape != (self.options.observation_steps, self.state_dim):
            raise ValueError(f"Robomimic HDF5 state window has invalid shape {states.shape}.")
        if actions.shape != (self.options.prediction_horizon, self.action_dim):
            raise ValueError(f"Robomimic HDF5 action window has invalid shape {actions.shape}.")
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError("Robomimic HDF5 sample must be finite.")
        return {
            "obs": {"state": torch.from_numpy(np.ascontiguousarray(states))},
            "action": torch.from_numpy(np.ascontiguousarray(actions)),
            "metadata": {"episode_id": _demo_sort_key(demo_name)[0], "timestep": start},
        }

    def close(self) -> None:
        """Close this process's lazy HDF5 handle."""

        if self._file is not None:
            self._file.close()
            self._file = None

    def __getstate__(self) -> dict[str, object]:
        """Drop process-local HDF5 handles before worker serialization."""

        state = dict(self.__dict__)
        state["_file"] = None
        return state

    def _handle(self) -> h5py.File:
        """Open and cache a read-only HDF5 handle in the current process."""

        if self._file is None:
            self._file = h5py.File(self.dataset_path, "r")
        return self._file

    def _read_states(self, demo: h5py.Group, selection: slice) -> np.ndarray[Any, Any]:
        """Flatten fields in configured order and concatenate them as ``(T,D)``."""

        values = [
            np.asarray(demo[f"obs/{key}"][selection], dtype=np.float32).reshape(
                -1, int(np.prod(self.field_shapes[key]))
            )
            for key in self.options.low_dim_keys
        ]
        result: np.ndarray[Any, Any] = np.concatenate(values, axis=-1).astype(
            np.float32, copy=False
        )
        return result


def _demo_sort_key(name: str) -> tuple[int, str]:
    """Sort conventional ``demo_<integer>`` names numerically and others last."""

    match = re.fullmatch(r"demo_(\d+)", name)
    return (int(match.group(1)), name) if match is not None else (2**63 - 1, name)


def _split_demo_names(names: list[str], val_ratio: float, seed: int, split: str) -> list[str]:
    """Return one deterministic, disjoint demonstration split."""

    if val_ratio == 0.0:
        return list(names) if split == "train" else []
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(names, dtype=object)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(names) * val_ratio)))
    if val_count >= len(names):
        val_count = len(names) - 1
    selected = shuffled[val_count:] if split == "train" else shuffled[:val_count]
    return sorted((str(value) for value in selected.tolist()), key=_demo_sort_key)


def _require_file(path: Path, label: str) -> Path:
    """Resolve one required data asset and produce a descriptive error."""

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Robomimic lowdim {label} asset does not exist: {resolved}")
    return resolved


__all__ = [
    "RobomimicHdf5LowdimDatasetOptions",
    "RobomimicHdf5LowdimSequenceDataset",
]
