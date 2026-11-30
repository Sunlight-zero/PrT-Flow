"""Episode-safe online ring, window ownership and checkpoint persistence."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from dp_modified.core.numpy_types import NumpyArray, NumpyMemmap
from dp_modified.data.offline_transitions import sha256_file
from dp_modified.rl.algorithms.sac_flow import replay_storage
from dp_modified.rl.algorithms.sac_flow.replay_batch import SACFlowSequenceBatch, _cumulative_fields


class OnlineSequenceReplay:
    """Episode-safe run-local replay for SAC-Flow training without offline data.

    Every field is stored in a fixed-capacity NumPy memmap. Absolute indices
    distinguish current ring rows from overwritten rows, while trajectory ids
    and terminal markers define legal ``(H,)`` sequence starts.
    """

    _FLOAT_FIELDS = (
        "observations",
        "actions",
        "rewards",
        "masks",
        "terminals",
        "next_observations",
    )

    def __init__(
        self,
        *,
        observation_dim: int,
        action_dim: int,
        horizon: int,
        discount: float,
        batch_size: int,
        capacity: int,
        run_dir: str | Path,
        seed: int = 0,
    ) -> None:
        """Create an empty ring.

        Args:
            observation_dim: Width ``D`` of one float32 state vector.
            action_dim: Width ``Da`` of one float32 action.
            horizon: Number ``H`` of episode-local transitions per sample.
            discount: Cumulative reward discount in ``(0,1]``.
            batch_size: Default number of sampled sequences.
            capacity: Maximum number of transitions retained by the ring.
            run_dir: Run root receiving ``replay_online_sequence/*.npy``.
            seed: NumPy sampling seed.
        """

        if min(observation_dim, action_dim, horizon, batch_size, capacity) <= 0:
            raise ValueError("online SAC-Flow replay dimensions and sizes must be positive.")
        if not 0.0 < discount <= 1.0:
            raise ValueError("online SAC-Flow replay discount must be in (0,1].")
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.discount = float(discount)
        self.batch_size = int(batch_size)
        self.capacity = int(capacity)
        self.log_dir = Path(run_dir).resolve() / "replay_online_sequence"
        self.total_added = 0
        self.size = 0
        self._valid_starts: list[int] = []
        self._valid_starts_head = 0
        self.rng = np.random.default_rng(seed)
        self._arrays: dict[str, NumpyMemmap] | None = None
        self._artifact_files: dict[str, Path] | None = None

    def __len__(self) -> int:
        """Return the number of currently retained transitions."""

        return self.size

    @property
    def valid_starts(self) -> list[int]:
        """Return an ordered snapshot of retained legal absolute starts.

        Returns:
            Integer list in ascending insertion order, matching checkpoint
            schema 1. Materialization costs O(number of legal starts); sampling
            and mixture weighting use the internal index and constant-time count.
        """

        return self._valid_starts[self._valid_starts_head:]

    @property
    def valid_start_count(self) -> int:
        """Return the number of retained legal starts without copying them."""

        return len(self._valid_starts) - self._valid_starts_head

    def add_transition(
        self,
        *,
        observation: NumpyArray,
        action: NumpyArray,
        reward: float,
        mask: float,
        terminal: float,
        next_observation: NumpyArray,
        trajectory_id: int = 0,
    ) -> int:
        """Append one transition and update legal episode-local starts.

        Args:
            observation: Float-compatible state with shape ``(D,)``.
            action: Float-compatible action with shape ``(Da,)``.
            reward: Scalar environment reward.
            mask: Scalar bootstrap mask.
            terminal: Scalar done marker including truncation.
            next_observation: Float-compatible next state with shape ``(D,)``.
            trajectory_id: Non-negative collector episode identifier.

        Returns:
            Physical ring slot receiving the transition.
        """

        if trajectory_id < 0:
            raise ValueError("trajectory_id must be non-negative.")
        values = {
            "observations": np.asarray(observation, dtype=np.float32),
            "actions": np.asarray(action, dtype=np.float32),
            "rewards": np.asarray(reward, dtype=np.float32),
            "masks": np.asarray(mask, dtype=np.float32),
            "terminals": np.asarray(terminal, dtype=np.float32),
            "next_observations": np.asarray(next_observation, dtype=np.float32),
        }
        expected = {
            "observations": (self.observation_dim,),
            "actions": (self.action_dim,),
            "rewards": (),
            "masks": (),
            "terminals": (),
            "next_observations": (self.observation_dim,),
        }
        arrays = self._ensure_arrays()
        absolute = self.total_added
        slot = absolute % self.capacity
        for name, value in values.items():
            if tuple(value.shape) != expected[name] or not np.all(np.isfinite(value)):
                raise ValueError(
                    f"online transition {name!r} must be finite with shape {expected[name]}, got {value.shape}."
                )
            arrays[name][slot] = value
        arrays["absolute_indices"][slot] = absolute
        arrays["trajectory_ids"][slot] = trajectory_id
        self.total_added += 1
        self.size = min(self.size + 1, self.capacity)
        oldest = self.total_added - self.size
        while (
            self._valid_starts_head < len(self._valid_starts)
            and self._valid_starts[self._valid_starts_head] < oldest
        ):
            self._valid_starts_head += 1
        # Each expired entry is visited once. Compact only after at least half
        # the allocation expires, keeping amortized O(1) indexing maintenance.
        if self._valid_starts_head > 0 and self._valid_starts_head * 2 >= len(self._valid_starts):
            self._valid_starts = self._valid_starts[self._valid_starts_head:]
            self._valid_starts_head = 0
        candidate = absolute - self.horizon + 1
        if candidate >= oldest and self._is_legal_start(candidate):
            self._valid_starts.append(candidate)
        return slot

    def can_sample(self, batch_size: int) -> bool:
        """Check whether a positive batch can sample at least one legal start.

        Args:
            batch_size: Requested number of sequences, sampled with replacement.

        Returns:
            Whether the requested batch is positive and a legal start exists.
        """

        return batch_size > 0 and self.valid_start_count > 0

    def sample(self, *, batch_size: int | None = None) -> SACFlowSequenceBatch:
        """Sample legal episode-local windows with replacement.

        Args:
            batch_size: Optional positive number of sequences.

        Returns:
            Float32 batch whose fields use shapes ``(B,D)`` and ``(B,H,*)``.
        """

        requested = self.batch_size if batch_size is None else int(batch_size)
        if not self.can_sample(requested):
            raise ValueError("online SAC-Flow replay has no legal episode-local sequence yet.")
        positions = self.rng.choice(self.valid_start_count, size=requested, replace=True)
        starts = np.fromiter(
            (self._valid_starts[self._valid_starts_head + int(position)] for position in positions),
            dtype=np.int64,
            count=requested,
        )
        absolute = starts[:, None] + np.arange(self.horizon, dtype=np.int64)[None, :]
        fields = self._read_absolute(absolute)
        rewards, masks, terminals, valid = _cumulative_fields(
            fields["rewards"], fields["masks"], fields["terminals"], self.discount
        )
        next_actions = np.empty_like(fields["actions"])
        for batch_index in range(requested):
            for time_index in range(self.horizon):
                current = int(absolute[batch_index, time_index])
                next_absolute = current + 1
                if self._same_trajectory(current, next_absolute):
                    next_actions[batch_index, time_index] = self._row("actions", next_absolute)
                else:
                    next_actions[batch_index, time_index] = fields["actions"][batch_index, time_index]
        return SACFlowSequenceBatch(
            observations=torch.from_numpy(fields["observations"][:, 0].copy()),
            full_observations=torch.from_numpy(fields["observations"].copy()),
            actions=torch.from_numpy(fields["actions"].copy()),
            rewards=torch.from_numpy(rewards),
            masks=torch.from_numpy(masks),
            terminals=torch.from_numpy(terminals),
            valid=torch.from_numpy(valid),
            next_observations=torch.from_numpy(fields["next_observations"].copy()),
            next_actions=torch.from_numpy(next_actions.copy()),
        )

    def state_dict(self) -> dict[str, object]:
        """Flush arrays and return ring coordinates, legal starts, RNG, and hashes."""

        self._flush()
        return {
            "schema_version": 1,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "horizon": self.horizon,
            "discount": self.discount,
            "batch_size": self.batch_size,
            "capacity": self.capacity,
            "total_added": self.total_added,
            "size": self.size,
            "valid_starts": self.valid_starts,
            "rng_state": self.rng.bit_generator.state,
            "artifact_hashes": self._artifact_hashes(),
        }

    def load_state_dict(
        self,
        state: Mapping[str, object],
        artifacts: Mapping[str, Path] | None = None,
    ) -> None:
        """Restore a strict ring checkpoint and reject altered artifacts.

        Args:
            state: Schema-1 coordinates, ascending unique legal starts, NumPy
                RNG state, and hashes returned by :meth:`state_dict`.
            artifacts: Optional complete mapping of field names to saved memmaps.

        Returns:
            None after restoring the ring, ordered sampling index, and RNG.
        """

        if state.get("schema_version") != 1:
            raise ValueError("unsupported online SAC-Flow replay state schema.")
        for name, expected in (
            ("observation_dim", self.observation_dim),
            ("action_dim", self.action_dim),
            ("horizon", self.horizon),
            ("batch_size", self.batch_size),
            ("capacity", self.capacity),
        ):
            if state.get(name) != expected:
                raise ValueError(f"online SAC-Flow replay {name} is incompatible.")
        discount = state.get("discount")
        if not isinstance(discount, (float, int)) or float(discount) != self.discount:
            raise ValueError("online SAC-Flow replay discount is incompatible.")
        total_added = state.get("total_added")
        size = state.get("size")
        starts = state.get("valid_starts")
        rng_state = state.get("rng_state")
        hashes = state.get("artifact_hashes")
        if not isinstance(total_added, int) or total_added < 0:
            raise ValueError("online SAC-Flow total_added must be non-negative.")
        if not isinstance(size, int) or size < 0 or size > self.capacity or size > total_added:
            raise ValueError("online SAC-Flow size is invalid.")
        if not isinstance(starts, list) or not all(isinstance(value, int) for value in starts):
            raise ValueError("online SAC-Flow valid_starts must be an integer list.")
        if any(left >= right for left, right in zip(starts, starts[1:])):
            raise ValueError("online SAC-Flow valid_starts must be ascending and unique.")
        if not isinstance(rng_state, Mapping) or not isinstance(hashes, Mapping):
            raise ValueError("online SAC-Flow replay is missing RNG or artifact hashes.")
        self.total_added = total_added
        self.size = size
        self._open_arrays(artifacts=artifacts)
        expected_hashes = {str(key): str(value) for key, value in hashes.items()}
        if self._artifact_hashes() != expected_hashes:
            raise ValueError("online SAC-Flow replay artifact hash does not match checkpoint.")
        self._valid_starts = [int(value) for value in starts]
        self._valid_starts_head = 0
        oldest = self.total_added - self.size
        if any(start < oldest or not self._is_legal_start(start) for start in self.valid_starts):
            raise ValueError("online SAC-Flow checkpoint contains an invalid sequence start.")
        self.rng.bit_generator.state = dict(rng_state)

    def artifact_paths(self) -> dict[str, Path]:
        """Return the complete replay memmap set after at least one append."""

        if self.total_added == 0:
            return {}
        self._ensure_arrays()
        self._flush()
        assert self._artifact_files is not None
        return dict(self._artifact_files)

    def close(self) -> None:
        """Flush and release ring mappings without deleting their files."""

        if self._arrays is not None:
            replay_storage._close_owned_memmaps(self._arrays)
            if not self._arrays:
                self._arrays = None

    def _paths(self) -> dict[str, Path]:
        """Return canonical storage paths for all float and index fields."""

        return {
            **{name: self.log_dir / f"{name}.npy" for name in self._FLOAT_FIELDS},
            "absolute_indices": self.log_dir / "absolute_indices.npy",
            "trajectory_ids": self.log_dir / "trajectory_ids.npy",
        }

    def _ensure_arrays(self) -> dict[str, NumpyMemmap]:
        """Create fixed-capacity memmaps lazily and return them."""

        if self._arrays is None:
            self._open_arrays()
        assert self._arrays is not None
        return self._arrays

    def _open_arrays(self, *, artifacts: Mapping[str, Path] | None = None) -> None:
        """Open standard run files or a resolved checkpoint artifact set."""

        paths = self._paths()
        if artifacts is not None:
            if set(artifacts) != set(paths):
                raise ValueError("online SAC-Flow replay artifact set is incomplete or unexpected.")
            paths = {name: Path(path).resolve() for name, path in artifacts.items()}
        self.log_dir.mkdir(parents=True, exist_ok=True)
        shapes = {
            "observations": (self.capacity, self.observation_dim),
            "actions": (self.capacity, self.action_dim),
            "rewards": (self.capacity,),
            "masks": (self.capacity,),
            "terminals": (self.capacity,),
            "next_observations": (self.capacity, self.observation_dim),
            "absolute_indices": (self.capacity,),
            "trajectory_ids": (self.capacity,),
        }
        arrays: dict[str, NumpyMemmap] = {}
        for name, path in paths.items():
            dtype = np.int64 if name in {"absolute_indices", "trajectory_ids"} else np.float32
            if path.is_file():
                array = np.load(path, mmap_mode="r+", allow_pickle=False)
                if tuple(array.shape) != shapes[name] or array.dtype != np.dtype(dtype):
                    raise ValueError(f"online SAC-Flow replay artifact {name!r} has incompatible shape/dtype.")
                arrays[name] = array
            else:
                if artifacts is not None:
                    raise FileNotFoundError(f"online SAC-Flow replay artifact does not exist: {path}")
                arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shapes[name])
        self._arrays = arrays
        self._artifact_files = dict(paths)

    def _row(self, field: str, absolute: int) -> NumpyArray:
        """Read a retained absolute row and reject overwritten coordinates."""

        arrays = self._ensure_arrays()
        slot = absolute % self.capacity
        if int(arrays["absolute_indices"][slot]) != absolute:
            raise ValueError(f"online SAC-Flow absolute transition {absolute} is not retained.")
        return np.asarray(arrays[field][slot], dtype=np.float32)

    def _same_trajectory(self, left: int, right: int) -> bool:
        """Return whether two retained adjacent absolute rows share a trajectory."""

        oldest = self.total_added - self.size
        if right < oldest or right >= self.total_added:
            return False
        arrays = self._ensure_arrays()
        for absolute in (left, right):
            if int(arrays["absolute_indices"][absolute % self.capacity]) != absolute:
                return False
        return int(arrays["trajectory_ids"][left % self.capacity]) == int(
            arrays["trajectory_ids"][right % self.capacity]
        )

    def _is_legal_start(self, start: int) -> bool:
        """Validate one complete retained ``H`` window against episode markers."""

        if start < self.total_added - self.size or start + self.horizon > self.total_added:
            return False
        arrays = self._ensure_arrays()
        first_trajectory: int | None = None
        for offset in range(self.horizon):
            absolute = start + offset
            slot = absolute % self.capacity
            if int(arrays["absolute_indices"][slot]) != absolute:
                return False
            trajectory = int(arrays["trajectory_ids"][slot])
            if first_trajectory is None:
                first_trajectory = trajectory
            if trajectory != first_trajectory:
                return False
            if offset < self.horizon - 1 and float(arrays["terminals"][slot]) != 0.0:
                return False
        return True

    def _read_absolute(self, absolute: NumpyArray) -> dict[str, NumpyArray]:
        """Read float fields at complete absolute index matrix ``(B,H)``."""

        shape = absolute.shape
        result: dict[str, NumpyArray] = {}
        for name in self._FLOAT_FIELDS:
            values = [self._row(name, int(index)) for index in absolute.reshape(-1).tolist()]
            tail = np.asarray(values[0]).shape
            result[name] = np.stack(values, axis=0).reshape(shape + tail).astype(np.float32, copy=False)
        return result

    def _flush(self) -> None:
        """Flush every open memmap at a checkpoint boundary."""

        if self._arrays is not None:
            for array in self._arrays.values():
                array.flush()

    def _artifact_hashes(self) -> dict[str, str]:
        """Return SHA-256 for every complete replay artifact file."""

        if self.total_added == 0:
            return {}
        self._ensure_arrays()
        self._flush()
        assert self._artifact_files is not None
        return {name: sha256_file(path) for name, path in self._artifact_files.items()}
