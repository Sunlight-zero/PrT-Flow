"""Source-physical replay with an append log and immutable resume artifacts."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np

from dp_modified.core.numpy_types import NumpyArray, NumpyMemmap
from dp_modified.data.offline_transitions import OfflineTransitionSource, sha256_file
from dp_modified.rl.algorithms.sac_flow import replay_storage
from dp_modified.rl.algorithms.sac_flow.options import SourceSequenceBoundary
from dp_modified.rl.algorithms.sac_flow.replay_batch import SACFlowSequenceBatch
from dp_modified.rl.algorithms.sac_flow.source_sampling import (
    SourceSequenceSampler, _make_sequence_batch, _resolve_observation_key,
)


class SourceCompatibleReplay:
    """Static-source plus append-log replay with the author's ring semantics."""

    def __init__(
        self,
        source: OfflineTransitionSource,
        *,
        manifest_path: str | Path | None,
        horizon: int,
        discount: float,
        batch_size: int,
        dataset_proportion: float,
        buffer_size: int,
        online_capacity: int,
        run_dir: str | Path,
        seed: int = 0,
        observation_key: str | None = None,
        source_sequence_boundary: SourceSequenceBoundary = "episode_end",
    ) -> None:
        """Create a replay view without copying static source arrays.

        Args:
            source: Prepared offline arrays opened read-only.
            manifest_path: Source manifest used for resume hash validation.
            horizon: SAC-Flow window length ``H``.
            discount: Cumulative reward discount.
            batch_size: Default sampled sequence count.
            dataset_proportion: Offline prefix proportion.
            buffer_size: Author replay capacity option.
            online_capacity: Maximum online records reserved for this run.
            run_dir: Run-local directory for append-log memmaps.
            seed: Source sampler RNG seed.
            observation_key: Source observation field, inferred for singleton sources.
            source_sequence_boundary: Source-only boundary rule; terminated-only
                ignores static source timeouts without changing online flags.

        Returns:
            A physical replay view with unchanged source bootstrap masks.
        """

        if buffer_size <= 0 or online_capacity <= 0:
            raise ValueError("SAC-Flow buffer_size and online_capacity must be positive.")
        self.source = source
        self.observation_key = _resolve_observation_key(source, observation_key)
        requested_manifest_path = manifest_path
        if requested_manifest_path is None:
            requested_manifest_path = source.manifest_path
        self.manifest_path = None if requested_manifest_path is None else Path(requested_manifest_path).resolve()
        if self.manifest_path is None:
            encoded = json.dumps(source.manifest.to_dict(), sort_keys=True, separators=(",", ":")).encode()
            self.manifest_hash = hashlib.sha256(encoded).hexdigest()
        else:
            self.manifest_hash = sha256_file(self.manifest_path)
        self.offline_size = int(len(source) * dataset_proportion)
        if self.offline_size < horizon:
            raise ValueError("offline source prefix is shorter than the SAC-Flow horizon.")
        self.capacity = max(int(buffer_size), self.offline_size + 1)
        self.pointer = self.offline_size
        self.size = self.offline_size
        self.horizon = int(horizon)
        self.discount = float(discount)
        self.online_capacity = int(online_capacity)
        self.run_dir = Path(run_dir).resolve()
        self.log_dir = self.run_dir / "replay_online"
        self._arrays: dict[str, NumpyMemmap] | None = None
        self._physical_slots: NumpyMemmap | None = None
        self._artifact_files: dict[str, Path] | None = None
        self.committed_online_count = 0
        self._latest_by_slot: dict[int, int] = {}
        self._last_trajectory_id: int | None = None
        self._sequence_boundary_log_indices: set[int] = set()
        self.sampler = SourceSequenceSampler(
            source,
            horizon=horizon,
            discount=discount,
            batch_size=batch_size,
            dataset_proportion=dataset_proportion,
            seed=seed,
            observation_key=self.observation_key,
            source_sequence_boundary=source_sequence_boundary,
        )

    def __len__(self) -> int:
        """Return the author-visible replay size ``size``."""

        return int(self.size)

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
        """Append one online transition and return its physical ring slot.

        The update is exactly ``write(pointer); pointer=(pointer+1)%capacity;
        size=max(pointer,size)``.  The append log records the committed prefix
        separately so an interrupted tail is never visible after resume.

        Args:
            observation: Finite float-compatible state ``(D,)``.
            action: Finite float-compatible primitive action ``(Da,)``.
            reward: Finite scalar reward for this primitive transition.
            mask: Scalar bootstrap mask, independent of sequence boundaries.
            terminal: Scalar done marker, including truncation.
            next_observation: Finite successor state ``(D,)`` before reset.
            trajectory_id: Non-negative collector episode id. A changed id
                marks the previous online row as a virtual sequence boundary.

        Returns:
            Physical ring slot. Boundary metadata never changes prior memmap
            rows or their checkpoint hashes. A restored older checkpoint with
            unknown predecessor id conservatively cuts at its first append.
        """

        if not isinstance(trajectory_id, int) or isinstance(trajectory_id, bool) or trajectory_id < 0:
            raise ValueError("SAC-Flow trajectory_id must be a non-negative integer.")
        if self.committed_online_count >= self.online_capacity:
            raise RuntimeError("SAC-Flow online append capacity is exhausted.")
        arrays = self._ensure_log()
        log_index = self.committed_online_count
        slot = int(self.pointer)
        values = {
            "observations": np.asarray(observation, dtype=np.float32),
            "actions": np.asarray(action, dtype=np.float32),
            "rewards": np.asarray(reward, dtype=np.float32),
            "masks": np.asarray(mask, dtype=np.float32),
            "terminals": np.asarray(terminal, dtype=np.float32),
            "next_observations": np.asarray(next_observation, dtype=np.float32),
        }
        expected = {
            "observations": self.source.observations[self.observation_key].shape[1:],
            "actions": self.source.actions.shape[1:],
            "rewards": (),
            "masks": (),
            "terminals": (),
            "next_observations": self.source.next_observations[self.observation_key].shape[1:],
        }
        for name, value in values.items():
            if tuple(value.shape) != tuple(expected[name]):
                raise ValueError(f"online transition {name!r} shape {value.shape} != {expected[name]}.")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"online transition {name!r} is non-finite.")
            arrays[name][log_index] = value
        assert self._physical_slots is not None
        self._physical_slots[log_index] = slot
        if (
            log_index > 0
            and self._last_trajectory_id != trajectory_id
            and float(arrays["terminals"][log_index - 1]) == 0.0
        ):
            self._sequence_boundary_log_indices.add(log_index - 1)
        overwritten_log_index = self._latest_by_slot.get(slot)
        if overwritten_log_index is not None:
            self._sequence_boundary_log_indices.discard(overwritten_log_index)
        self._latest_by_slot[slot] = log_index
        self._last_trajectory_id = trajectory_id
        self.committed_online_count += 1
        self.pointer = (self.pointer + 1) % self.capacity
        self.size = max(self.pointer, self.size)
        return slot

    def can_sample(self, batch_size: int) -> bool:
        """Return whether the visible physical range contains a full window."""

        return batch_size > 0 and self.size >= self.horizon

    def sample(self, *, batch_size: int | None = None) -> SACFlowSequenceBatch:
        """Sample author-compatible windows from the visible physical range."""

        requested = self.sampler.batch_size if batch_size is None else int(batch_size)
        if requested <= 0:
            raise ValueError("sample batch_size must be positive.")
        if self.size < self.horizon:
            raise ValueError(f"replay size {self.size} is smaller than horizon {self.horizon}.")
        starts = self.sampler.rng.integers(0, self.size - self.horizon + 1, size=requested)
        physical = starts[:, None] + np.arange(self.horizon, dtype=np.int64)[None, :]
        return _make_sequence_batch(self._read_visible, physical, self.source, self.size, self.discount)

    def state_dict(self) -> dict[str, object]:
        """Return replay metadata without embedding transition arrays.

        Returns:
            Schema-2 mapping containing source identity, ring coordinates,
            committed append-log count, sampler RNG state, and SHA-256 hashes
            of every committed artifact prefix. The last trajectory id and
            retained virtual-boundary log indices are saved independently of
            immutable transition artifacts.
        """

        self._flush_log()
        return {
            "schema_version": 2,
            "manifest_hash": self.manifest_hash,
            "offline_size": self.offline_size,
            "capacity": self.capacity,
            "pointer": self.pointer,
            "size": self.size,
            "online_capacity": self.online_capacity,
            "committed_online_count": self.committed_online_count,
            "horizon": self.horizon,
            "discount": self.discount,
            "sampler": self.sampler.state_dict(),
            "artifact_prefix_hashes": self._artifact_prefix_hashes(),
            "last_trajectory_id": self._last_trajectory_id,
            "sequence_boundary_log_indices": sorted(self._sequence_boundary_log_indices),
        }

    def load_state_dict(self, state: Mapping[str, object], artifacts: Mapping[str, Path] | None = None) -> None:
        """Restore ring metadata and committed append prefix.

        Args:
            state: State returned by :meth:`state_dict`.
            artifacts: Optional resolved append-log paths. If omitted, the
                current run's standard paths are used.

        Returns:
            ``None`` after ring metadata, committed append artifacts, and
            sampler RNG state have been restored and validated. Loading alone
            preserves sampling exactly. Earlier schema-2 checkpoints omit both
            trajectory fields; they retain unchanged samples and conservatively
            mark their last online row only when another transition is appended.
        """

        if state.get("schema_version") != 2:
            raise ValueError("unsupported SAC-Flow replay state schema.")
        if state.get("manifest_hash") != self.manifest_hash:
            raise ValueError("SAC-Flow prepared source manifest hash does not match checkpoint.")
        for name, expected in (
            ("offline_size", self.offline_size),
            ("capacity", self.capacity),
            ("horizon", self.horizon),
        ):
            value = state.get(name)
            if not isinstance(value, int) or value != expected:
                raise ValueError(f"SAC-Flow replay state {name!r} is incompatible: {value!r} != {expected!r}.")
        saved_online_capacity = state.get("online_capacity")
        if not isinstance(saved_online_capacity, int) or saved_online_capacity <= 0:
            raise ValueError("SAC-Flow replay state 'online_capacity' must be a positive integer.")
        if saved_online_capacity > self.online_capacity:
            raise ValueError(
                "SAC-Flow replay state 'online_capacity' cannot exceed the resumed run capacity: "
                f"{saved_online_capacity} > {self.online_capacity}."
            )
        pointer = state.get("pointer")
        size = state.get("size")
        committed_online_count = state.get("committed_online_count")
        for name, value in (
            ("pointer", pointer),
            ("size", size),
            ("committed_online_count", committed_online_count),
        ):
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"SAC-Flow replay state {name!r} must be a non-negative integer.")
        assert isinstance(pointer, int) and isinstance(size, int) and isinstance(committed_online_count, int)
        if pointer >= self.capacity or size > self.capacity:
            raise ValueError("SAC-Flow replay pointer/size is outside capacity.")
        if committed_online_count > saved_online_capacity:
            raise ValueError("SAC-Flow replay committed prefix exceeds checkpoint online capacity.")
        discount = state.get("discount")
        if not isinstance(discount, (int, float)) or float(discount) != self.discount:
            raise ValueError("SAC-Flow replay discount is incompatible.")
        self.pointer = pointer
        self.size = size
        self.committed_online_count = committed_online_count
        if self.committed_online_count > self.online_capacity:
            raise ValueError("SAC-Flow replay committed prefix exceeds online capacity.")
        sampler_state = state.get("sampler")
        if not isinstance(sampler_state, Mapping):
            raise ValueError("SAC-Flow replay state is missing sampler state.")
        artifact_prefix_hashes = state.get("artifact_prefix_hashes")
        if not isinstance(artifact_prefix_hashes, Mapping):
            raise ValueError("SAC-Flow replay state is missing append-prefix hashes.")
        self._open_log(artifacts=artifacts, saved_online_capacity=saved_online_capacity)
        expected_hashes = {str(name): str(value) for name, value in artifact_prefix_hashes.items()}
        actual_hashes = self._artifact_prefix_hashes()
        if expected_hashes != actual_hashes:
            raise ValueError("SAC-Flow replay committed append prefix hash does not match checkpoint.")
        self._rebuild_latest_slots()
        if len(self._latest_by_slot) > self.committed_online_count:
            raise ValueError("SAC-Flow replay append log contains an invalid committed prefix.")
        self._load_sequence_boundaries(state)
        self.sampler.load_state_dict(sampler_state)

    def _load_sequence_boundaries(self, state: Mapping[str, object]) -> None:
        """Restore virtual boundary metadata without mutating transition bytes.

        Args:
            state: Schema-2 replay mapping. New checkpoints contain both
                ``last_trajectory_id`` (nonnegative int or unknown ``None``)
                and sorted ``sequence_boundary_log_indices`` (retained ints).

        Returns:
            ``None`` after validating ownership of every virtual boundary.
            Missing both fields denotes an older checkpoint with an unknown
            predecessor trajectory; a partial pair is malformed.
        """

        fields = {"last_trajectory_id", "sequence_boundary_log_indices"}
        present = fields.intersection(state)
        if not present:
            self._last_trajectory_id = None
            self._sequence_boundary_log_indices = set()
            return
        if present != fields:
            raise ValueError("SAC-Flow replay sequence boundary metadata is incomplete.")
        last_trajectory_id = state["last_trajectory_id"]
        boundaries = state["sequence_boundary_log_indices"]
        if last_trajectory_id is not None and (
            not isinstance(last_trajectory_id, int)
            or isinstance(last_trajectory_id, bool)
            or last_trajectory_id < 0
            or self.committed_online_count == 0
        ):
            raise ValueError("SAC-Flow replay last_trajectory_id is invalid.")
        if (
            not isinstance(boundaries, list)
            or any(not isinstance(index, int) or isinstance(index, bool) for index in boundaries)
            or any(left >= right for left, right in zip(boundaries, boundaries[1:]))
        ):
            raise ValueError("SAC-Flow replay sequence boundaries must be sorted unique integers.")
        retained = set(self._latest_by_slot.values())
        if any(index not in retained or index >= self.committed_online_count - 1 for index in boundaries):
            raise ValueError("SAC-Flow replay sequence boundary does not name a retained predecessor.")
        self._last_trajectory_id = last_trajectory_id
        self._sequence_boundary_log_indices = set(boundaries)

    def artifact_paths(self) -> dict[str, Path]:
        """Return existing run-local append-log files for checkpoint refs."""

        if self.committed_online_count == 0:
            return {}
        self._ensure_log()
        self._flush_log()
        assert self._arrays is not None and self._physical_slots is not None
        assert self._artifact_files is not None
        return dict(self._artifact_files)

    def close(self) -> None:
        """Flush and release append-log mappings without deleting their files."""

        if self._arrays is not None:
            replay_storage._close_owned_memmaps(self._arrays)
            if not self._arrays:
                self._arrays = None
        if self._physical_slots is not None:
            replay_storage._close_memmap(self._physical_slots)
            self._physical_slots = None

    def _flush_log(self) -> None:
        """Durably flush the append prefix at a checkpoint boundary.

        Individual transitions remain immediately visible through the live
        memmaps and sampler.  A resumable committed prefix only exists when a
        checkpoint records its count and hashes, so flushing seven files on
        every environment frame adds I/O latency without improving the latest
        safe-checkpoint guarantee.
        """

        if self._arrays is None or self._physical_slots is None:
            return
        for array in self._arrays.values():
            array.flush()
        self._physical_slots.flush()

    def _artifact_prefix_hashes(self) -> dict[str, str]:
        """Hash only immutable committed rows of every append artifact.

        Returns:
            Mapping from the seven canonical artifact names to SHA-256 of the
            dtype/shape-tagged committed prefix. An offline checkpoint with no
            committed online rows returns an empty mapping.
        """

        if self.committed_online_count == 0:
            return {}
        self._ensure_log()
        assert self._arrays is not None and self._physical_slots is not None
        arrays: dict[str, NumpyArray] = {
            **self._arrays,
            "physical_slots": self._physical_slots,
        }
        result: dict[str, str] = {}
        for name, array in arrays.items():
            prefix = np.asarray(array[: self.committed_online_count])
            digest = hashlib.sha256()
            digest.update(str(prefix.dtype).encode("ascii"))
            digest.update(json.dumps(prefix.shape, separators=(",", ":")).encode("ascii"))
            digest.update(prefix.tobytes(order="C"))
            result[name] = digest.hexdigest()
        return result

    def _paths(self) -> dict[str, Path]:
        """Return canonical append-log paths."""

        return {
            "observations": self.log_dir / "observations.npy",
            "actions": self.log_dir / "actions.npy",
            "rewards": self.log_dir / "rewards.npy",
            "masks": self.log_dir / "masks.npy",
            "terminals": self.log_dir / "terminals.npy",
            "next_observations": self.log_dir / "next_observations.npy",
            "physical_slots": self.log_dir / "physical_slots.npy",
        }

    def _ensure_log(self) -> dict[str, NumpyMemmap]:
        """Create or open fixed-capacity append arrays lazily."""

        if self._arrays is not None:
            return self._arrays
        self._open_log()
        assert self._arrays is not None
        return self._arrays

    def _open_log(
        self,
        *,
        artifacts: Mapping[str, Path] | None = None,
        saved_online_capacity: int | None = None,
    ) -> None:
        """Open append files, expanding a smaller resumed capacity when needed.

        Args:
            artifacts: Optional writable checkpoint clones keyed by canonical
                replay field name. Their first dimension is the checkpoint's
                online capacity.
            saved_online_capacity: Positive checkpoint capacity when loading a
                resume. It may be smaller than the current cumulative budget;
                expanded files preserve exactly the committed prefix.

        Returns:
            ``None`` after opening current-capacity float32 arrays and the
            int64 physical-slot array.
        """

        paths = self._paths()
        if artifacts is not None:
            expected = set(paths)
            received = set(artifacts)
            if received != expected:
                raise ValueError(
                    "SAC-Flow replay artifact set is incomplete or unexpected: "
                    f"expected={sorted(expected)}, received={sorted(received)}."
                )
            for name, path in artifacts.items():
                paths[name] = Path(path).resolve()
                if not paths[name].is_file():
                    raise FileNotFoundError(f"SAC-Flow replay artifact does not exist: {paths[name]}")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        shapes = {
            "observations": self.source.observations[self.observation_key].shape[1:],
            "actions": self.source.actions.shape[1:],
            "rewards": (),
            "masks": (),
            "terminals": (),
            "next_observations": self.source.next_observations[self.observation_key].shape[1:],
        }
        if artifacts is not None and saved_online_capacity is None:
            raise ValueError("SAC-Flow resumed artifacts require their saved online capacity.")
        arrays: dict[str, NumpyMemmap] = {}
        for name, path in paths.items():
            if name == "physical_slots":
                continue
            shape = (self.online_capacity, *shapes[name])
            if path.is_file():
                opened = np.load(path, mmap_mode="r+", allow_pickle=False)
                saved_shape = None if saved_online_capacity is None else (saved_online_capacity, *shapes[name])
                if (
                    saved_shape is not None
                    and saved_online_capacity != self.online_capacity
                    and tuple(opened.shape) == saved_shape
                    and opened.dtype == np.dtype(np.float32)
                ):
                    expanded = self._expand_resumed_artifact(
                        name=name,
                        source=opened,
                        target_shape=shape,
                        dtype=np.dtype(np.float32),
                    )
                    paths[name] = expanded
                    opened = np.load(expanded, mmap_mode="r+", allow_pickle=False)
                if tuple(opened.shape) != shape or opened.dtype != np.dtype(np.float32):
                    raise ValueError(f"SAC-Flow append artifact {path} has incompatible shape/dtype.")
                arrays[name] = opened
            else:
                arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
        slot_path = paths["physical_slots"]
        if slot_path.is_file():
            slots = np.load(slot_path, mmap_mode="r+", allow_pickle=False)
            saved_slot_shape = None if saved_online_capacity is None else (saved_online_capacity,)
            if (
                saved_slot_shape is not None
                and saved_online_capacity != self.online_capacity
                and tuple(slots.shape) == saved_slot_shape
                and slots.dtype == np.dtype(np.int64)
            ):
                expanded = self._expand_resumed_artifact(
                    name="physical_slots",
                    source=slots,
                    target_shape=(self.online_capacity,),
                    dtype=np.dtype(np.int64),
                )
                paths["physical_slots"] = expanded
                slots = np.load(expanded, mmap_mode="r+", allow_pickle=False)
            if tuple(slots.shape) != (self.online_capacity,) or slots.dtype != np.dtype(np.int64):
                raise ValueError("SAC-Flow physical_slots artifact has incompatible shape/dtype.")
        else:
            slots = np.lib.format.open_memmap(slot_path, mode="w+", dtype=np.int64, shape=(self.online_capacity,))
        self._arrays = arrays
        self._physical_slots = slots
        self._artifact_files = dict(paths)

    def _expand_resumed_artifact(
        self,
        *,
        name: str,
        source: NumpyMemmap,
        target_shape: tuple[int, ...],
        dtype: np.dtype[np.generic],
    ) -> Path:
        """Clone a checkpoint array at the larger current online capacity.

        Args:
            name: Canonical replay field used in the expanded filename.
            source: Readable checkpoint clone with the saved-capacity shape.
            target_shape: Complete current-capacity shape, including all field
                dimensions.
            dtype: Required target dtype (float32 or int64).

        Returns:
            A sibling ``.npy`` path containing the committed source prefix and
            zero-initialized capacity for future online appends.
        """

        if source.filename is None:
            raise ValueError(f"SAC-Flow replay artifact {name!r} has no filesystem path.")
        source_path = Path(source.filename).resolve()
        target = source_path.with_name(f"{source_path.stem}.{name}.capacity-{self.online_capacity}.npy")
        if target.exists():
            raise FileExistsError(f"SAC-Flow expanded replay artifact already exists: {target}")
        expanded = np.lib.format.open_memmap(target, mode="w+", dtype=dtype, shape=target_shape)
        try:
            expanded[: self.committed_online_count] = source[: self.committed_online_count]
            expanded.flush()
        except BaseException:
            replay_storage._close_memmap(expanded)
            target.unlink(missing_ok=True)
            raise
        replay_storage._close_memmap(expanded)
        replay_storage._close_memmap(source)
        return target.resolve()

    def _rebuild_latest_slots(self) -> None:
        """Index only the committed append prefix, ignoring crash-tail rows."""

        if self.committed_online_count == 0:
            self._latest_by_slot = {}
            return
        self._ensure_log()
        assert self._physical_slots is not None
        slots = np.asarray(self._physical_slots[: self.committed_online_count])
        self._latest_by_slot = {int(slot): index for index, slot in enumerate(slots.tolist())}

    def _read_visible(self, physical: NumpyArray, source: OfflineTransitionSource, limit: int) -> dict[str, NumpyArray]:
        """Read visible slots without converting unsampled source rows.

        Args:
            physical: Integer physical indices with shape ``(B,H)``.
            source: Reader-contract source argument; this replay owns its source.
            limit: Visible ring size, used in invalid-slot diagnostics.

        Returns:
            Float32 arrays preserving index order: observations and
            next_observations ``(B,H,D)``, actions ``(B,H,Da)``, and rewards,
            masks, terminals ``(B,H)``. Committed online rows override source
            rows. The configured source rule uses termination alone or together
            with truncation; bootstrap masks remain unchanged. Flags combine after
            indexing so sampling does not materialize a full source array.
            Virtual boundaries from online trajectory changes override only
            the returned terminal flag, never the stored append prefix.
        """

        del source
        rows: dict[str, list[NumpyArray]] = {
            "observations": [],
            "actions": [],
            "rewards": [],
            "masks": [],
            "terminals": [],
            "next_observations": [],
        }
        for row in physical.reshape(-1).tolist():
            row_index = int(row)
            log_index = self._latest_by_slot.get(row_index)
            if log_index is not None and log_index < self.committed_online_count:
                self._ensure_log()
                assert self._arrays is not None
                for name in rows:
                    if name == "terminals" and log_index in self._sequence_boundary_log_indices:
                        rows[name].append(np.asarray(1.0, dtype=np.float32))
                    else:
                        rows[name].append(np.asarray(self._arrays[name][log_index]))
            elif row_index < self.offline_size:
                for name, array in (
                    ("observations", self.source.observations[self.observation_key]),
                    ("actions", self.source.actions),
                    ("rewards", self.source.rewards),
                    ("masks", self.source.bootstrap_masks),
                    ("next_observations", self.source.next_observations[self.observation_key]),
                ):
                    rows[name].append(np.asarray(array[row_index], dtype=np.float32))
                rows["terminals"].append(np.asarray(
                    self.source.terminated[row_index] or (
                        self.sampler.source_sequence_boundary == "episode_end"
                        and self.source.truncated[row_index]
                    ),
                    dtype=np.float32,
                ))
            else:
                raise ValueError(f"SAC-Flow replay physical slot {row_index} is not visible below size={limit}.")
        shape = physical.shape
        return {name: np.stack(values, axis=0).reshape(shape + np.asarray(values[0]).shape) for name, values in rows.items()}
