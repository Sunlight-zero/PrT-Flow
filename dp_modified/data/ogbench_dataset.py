"""Episode-aware low-dimensional sequence access for OGBench NPZ files."""

from __future__ import annotations

from dp_modified.core.numpy_types import NumpyArray, NumpyFloat32Array

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from dp_modified.core.types import BatchDict


@dataclass(frozen=True)
class OGBenchSequenceDatasetConfig:
    """OGBench complete-window indexing and optional boundary padding."""

    horizon: int
    obs_steps: int
    max_samples: int | None = None
    pad_before: int = 0
    pad_after: int = 0
    val_ratio: float = 0.0
    split: str = "train"


@dataclass(frozen=True)
class OGBenchDataSpec:
    """Describe the OGBench field used as the policy observation.

    Attributes:
        observation_key: Batch observation key.  OGBench state data uses
            ``"state"`` and is returned as ``(T_o, D)`` float32 tensors.
        action_clip_epsilon: Margin used when clipping actions to
            ``[-1 + epsilon, 1 - epsilon]``.
    """

    observation_key: str = "state"
    action_clip_epsilon: float = 1.0e-5


@lru_cache(maxsize=None)
def load_ogbench_arrays(
    dataset_path: str,
) -> tuple[NumpyArray, NumpyArray, NumpyArray]:
    """Load and share the three required arrays from one NPZ file.

    Args:
        dataset_path: Absolute or stable string path to an OGBench NPZ file.

    Returns:
        ``(observations, actions, terminals)``. Observations and actions are
        float32 arrays with shapes ``(N, D)`` and ``(N, Da)``; terminals is a
        float32 ``(N,)`` array. All arrays are read-only and remain cached for
        the lifetime of the Python process.

    Raises:
        ValueError: If a required field is absent or has an incompatible rank.
    """

    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"OGBench dataset does not exist: {path}")
    try:
        with np.load(path, allow_pickle=False) as file:
            missing = [key for key in ("observations", "actions", "terminals") if key not in file]
            if missing:
                raise ValueError(f"OGBench NPZ is missing required fields: {missing}")
            observations = np.asarray(file["observations"], dtype=np.float32).copy()
            actions = np.asarray(file["actions"], dtype=np.float32).copy()
            terminals = np.asarray(file["terminals"], dtype=np.float32).reshape(-1).copy()
    except (OSError, ValueError, TypeError) as error:
        if isinstance(error, ValueError) and "missing required fields" in str(error):
            raise
        raise ValueError(f"Could not read OGBench NPZ {path}: {error}") from error

    if observations.ndim != 2 or actions.ndim != 2 or terminals.ndim != 1:
        raise ValueError(
            "OGBench arrays must have shapes observations=(N,D), actions=(N,Da), terminals=(N,), "
            f"got {observations.shape}, {actions.shape}, {terminals.shape}."
        )
    if not (len(observations) == len(actions) == len(terminals)):
        raise ValueError(
            "OGBench observations, actions, and terminals must have the same first dimension, "
            f"got {len(observations)}, {len(actions)}, {len(terminals)}."
        )
    for array in (observations, actions, terminals):
        array.flags.writeable = False
    return observations, actions, terminals


class OGBenchSequenceDataset(Dataset[BatchDict]):
    """Return complete, episode-local action chunks from an OGBench NPZ.

    The reference SAC-Flow loader samples windows that can cross terminal
    boundaries and carries a ``valid`` mask. This adapter deliberately keeps
    the repository ``BatchDict`` contract instead: every item contains only
    ``obs[spec.observation_key]`` with shape ``(1, D)`` and ``action`` with
    shape ``(T_p, D_a)``. Windows never cross an episode, and edge padding is
    implemented only through the existing ``pad_before``/``pad_after``
    configuration semantics.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        config: OGBenchSequenceDatasetConfig,
        spec: OGBenchDataSpec,
    ) -> None:
        """Open one NPZ once and build a compact NumPy window index.

        Args:
            dataset_path: NPZ containing ``observations``, ``actions`` and
                ``terminals`` arrays.
            config: Shared sequence settings. ``horizon`` is ``T_p`` and
                ``obs_steps`` must be one for the OGBench contract.
            spec: Observation field name and action clipping margin.

        Raises:
            ValueError: If sequence settings, clipping, or array shapes are
                invalid.
        """

        self.dataset_path = Path(dataset_path)
        self.config = config
        self.spec = spec
        if config.obs_steps != 1:
            raise ValueError(
                "OGBenchSequenceDataset keeps the observation time axis at length 1; "
                f"got obs_steps={config.obs_steps}."
            )
        if config.horizon <= 0:
            raise ValueError(f"OGBench sequence horizon must be positive, got {config.horizon}.")
        if config.pad_before < 0 or config.pad_after < 0:
            raise ValueError("OGBench pad_before and pad_after must be non-negative.")
        if not 0.0 <= spec.action_clip_epsilon < 1.0:
            raise ValueError(
                "OGBench action_clip_epsilon must be in [0, 1), "
                f"got {spec.action_clip_epsilon}."
            )
        if config.split not in {"train", "val", "validation"}:
            raise ValueError(f"Unsupported OGBench split {config.split!r}; use 'train' or 'val'.")
        if config.val_ratio != 0.0:
            raise ValueError("OGBench uses official train/validation files; val_ratio must be zero.")

        self.observations, self.actions, self.terminals = load_ogbench_arrays(
            str(self.dataset_path.resolve())
        )
        if spec.observation_key != "state":
            raise ValueError(
                "OGBench NPZ observations are exposed under the fixed low-dimensional key 'state'; "
                f"got {spec.observation_key!r}."
            )
        self.episode_starts, self.episode_ends = _episode_bounds(self.terminals)
        self.indices = self._build_indices(config.max_samples)

    def __len__(self) -> int:
        """Return the number of valid episode-local sequence windows."""

        return int(self.indices.shape[0])

    def __getitem__(self, index: int) -> BatchDict:
        """Return one sample with ``state=(1,D)`` and ``action=(T_p,D_a)``.

        Args:
            index: Compact window index in ``[0, len(self))``.

        Returns:
            A ``BatchDict`` with exactly ``obs`` and ``action``. Both tensors
            are float32; no reward, terminal, next observation, validity mask,
            or other top-level field is returned.
        """

        sample_start, sample_end, buffer_start, buffer_end = self.indices[index].tolist()
        observation = np.asarray(self.observations[buffer_start], dtype=np.float32)
        action = np.asarray(self.actions[buffer_start:buffer_end], dtype=np.float32)
        if buffer_start != sample_start or buffer_end != sample_end:
            action = _edge_pad_action(
                action,
                before=buffer_start - sample_start,
                after=sample_end - buffer_end,
            )
        action = np.clip(
            action,
            -1.0 + self.spec.action_clip_epsilon,
            1.0 - self.spec.action_clip_epsilon,
        ).astype(np.float32, copy=False)
        return {
            "obs": {self.spec.observation_key: torch.from_numpy(observation[None].copy())},
            "action": torch.from_numpy(action.copy()),
        }

    def _build_indices(self, max_samples: int | None) -> NumpyArray:
        """Build ``(sample_start, sample_end, buffer_start, buffer_end)`` rows.

        The output is a compact int64 NumPy array rather than a Python tuple
        per transition. ``max_samples`` is applied while allocating/filling
        this array, so smoke configurations never first materialize all
        windows from a multi-million-transition file.
        """

        counts = np.maximum(
            0,
            self.episode_ends
            - self.episode_starts
            - self.config.horizon
            + self.config.pad_before
            + self.config.pad_after
            + 1,
        )
        total = int(counts.sum())
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError(f"OGBench max_samples must be positive, got {max_samples}.")
            total = min(total, int(max_samples))
        indices = np.empty((total, 4), dtype=np.int64)
        cursor = 0
        for episode_start, episode_end, count in zip(
            self.episode_starts, self.episode_ends, counts, strict=True
        ):
            if cursor >= total:
                break
            episode_count = min(int(count), total - cursor)
            sample_start = np.arange(
                int(episode_start) - self.config.pad_before,
                int(episode_start) - self.config.pad_before + episode_count,
                dtype=np.int64,
            )
            sample_end = sample_start + self.config.horizon
            buffer_start = np.maximum(sample_start, int(episode_start))
            buffer_end = np.minimum(sample_end, int(episode_end))
            indices[cursor : cursor + episode_count] = np.stack(
                (sample_start, sample_end, buffer_start, buffer_end), axis=1
            )
            cursor += episode_count
        return indices[:cursor]


def _episode_bounds(terminals: NumpyArray) -> tuple[NumpyArray, NumpyArray]:
    """Convert terminal flags into parallel episode start/end arrays.

    Args:
        terminals: Float-like ``(N,)`` terminal flags where positive entries
            terminate the transition at that index.

    Returns:
        Two int64 arrays. Each pair ``[start, end)`` is one episode. A missing
        final terminal is treated as an implicit boundary at ``N`` so malformed
        but otherwise usable fixtures fail safely without crossing data.
    """

    if terminals.ndim != 1 or terminals.size == 0:
        raise ValueError("OGBench terminals must be a non-empty rank-1 array.")
    ends = np.flatnonzero(terminals > 0).astype(np.int64) + 1
    if ends.size == 0 or int(ends[-1]) != terminals.size:
        ends = np.concatenate((ends, np.asarray([terminals.size], dtype=np.int64)))
    starts = np.concatenate((np.asarray([0], dtype=np.int64), ends[:-1]))
    if np.any(ends <= starts):
        raise ValueError("OGBench terminals define an empty or non-increasing episode.")
    return starts, ends


def _edge_pad_action(action: NumpyFloat32Array, *, before: int, after: int) -> NumpyFloat32Array:
    """Edge-pad an action array to a requested window length.

    Args:
        action: Float32 action slice with shape ``(T_valid, D_a)``.
        before: Number of rows to prepend using the first valid action.
        after: Number of rows to append using the last valid action.

    Returns:
        Float32 array with shape ``(before + T_valid + after, D_a)``.
    """

    if action.ndim != 2 or len(action) == 0:
        raise ValueError("Cannot edge-pad an empty or non-matrix OGBench action slice.")
    return np.pad(action, ((before, after), (0, 0)), mode="edge")
