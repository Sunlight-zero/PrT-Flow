"""Sequential offline shard rotation followed by the existing online replay."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from dp_modified.core.numpy_types import NumpyArray
from dp_modified.data.offline_transitions import OfflineTransitionSource, load_offline_transition_source, sha256_file
from dp_modified.rl.algorithms.sac_flow.replay import SACFlowSequenceBatch, SourceCompatibleReplay


class RotatingSourceReplay:
    """Map one prepared shard at a time; retain the final shard for online RL."""

    def __init__(self, source: OfflineTransitionSource, *, horizon: int, discount: float, batch_size: int, buffer_size: int, online_capacity: int, run_dir: Path, seed: int, observation_key: str, replace_interval: int) -> None:
        """Construct a sorted, hash-checked, source-physical collection replay.

        Args:
            source: Collection's first source with relative rotation_manifests
                and matching rotation_hashes in explicitly named metadata.
            horizon: Physical sequence length H.
            discount: Reward-prefix discount.
            batch_size: Sampled sequence count B.
            buffer_size: Online replay capacity, enlarged to fit current shard.
            online_capacity: Run's maximum number of append records.
            run_dir: Run-local online replay artifact directory.
            seed: NumPy sampler seed, retained across shard changes.
            observation_key: Singleton flat state field.
            replace_interval: Rotate before offline iterations divisible by it.

        Returns:
            A replay with one live read-only source and a durable rotation cursor.
        """

        if source.manifest_path is None:
            raise ValueError("rotating source requires a collection manifest path.")
        root = source.manifest_path.parent
        paths = source.manifest.metadata.get("rotation_manifests")
        hashes = source.manifest.metadata.get("rotation_hashes")
        if not isinstance(paths, list) or not paths or not all(isinstance(v, str) for v in paths) or not isinstance(hashes, list) or len(paths) != len(hashes) or not all(isinstance(v, str) for v in hashes):
            raise ValueError("rotation metadata requires nonempty aligned manifest/hash lists.")
        self.paths = tuple((root / value).resolve() for value in cast(list[str], paths))
        if any(root.resolve() not in path.parents for path in self.paths):
            raise ValueError("rotation shard paths must stay inside the collection directory.")
        self.hashes = tuple(cast(list[str], hashes))
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("rotation shard manifests must be unique.")
        for path, digest in zip(self.paths, self.hashes, strict=True):
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"rotation shard manifest is missing or changed: {path}")
        self.collection_hash = sha256_file(source.manifest_path)
        self.expected_environment = source.manifest.environment
        self.expected_action_shape = source.actions.shape[1:]
        self.expected_observation_shape = source.observations[observation_key].shape[1:]
        self.replace_interval = replace_interval
        self.horizon, self.discount, self.batch_size = horizon, discount, batch_size
        self.buffer_size, self.online_capacity, self.run_dir = buffer_size, online_capacity, run_dir
        self.seed, self.observation_key = seed, observation_key
        self.index = 0
        self.replay = self._open(0)

    def _open(self, index: int) -> SourceCompatibleReplay:
        """Open/validate one shard at index without copying source arrays."""

        path = self.paths[index]
        if sha256_file(path) != self.hashes[index]:
            raise ValueError("rotating source shard manifest hash changed.")
        source = load_offline_transition_source(path)
        if source.manifest.metadata.get("sequence_semantics") != "source_physical":
            raise ValueError("rotating source requires source_physical semantics.")
        if source.manifest.environment != self.expected_environment or source.actions.shape[1:] != self.expected_action_shape or source.observations[self.observation_key].shape[1:] != self.expected_observation_shape:
            raise ValueError("rotating shards disagree on task/state/action contract.")
        return SourceCompatibleReplay(source, manifest_path=path, horizon=self.horizon, discount=self.discount, batch_size=self.batch_size, dataset_proportion=1.0, buffer_size=self.buffer_size, online_capacity=self.online_capacity, run_dir=self.run_dir, seed=self.seed, observation_key=self.observation_key)

    def before_offline_step(self, iteration: int) -> None:
        """Rotate before a one-based offline iteration, preserving sample RNG."""

        requested = (iteration // self.replace_interval) % len(self.paths)
        if requested == self.index:
            return
        if self.replay.committed_online_count:
            raise ValueError("offline shard rotation cannot discard online replay.")
        rng_state = self.replay.sampler.rng.bit_generator.state
        self.replay.close()
        replay = self._open(requested)
        replay.sampler.rng.bit_generator.state = rng_state
        self.replay = replay
        self.index = requested

    def add_transition(self, *, observation: NumpyArray, action: NumpyArray, reward: float, mask: float, terminal: float, next_observation: NumpyArray, trajectory_id: int = 0) -> int:
        """Append one primitive online transition using the final shard replay."""

        return self.replay.add_transition(observation=observation, action=action, reward=reward, mask=mask, terminal=terminal, next_observation=next_observation, trajectory_id=trajectory_id)

    def can_sample(self, batch_size: int) -> bool:
        """Return whether current replay can sample batch_size sequences."""

        return self.replay.can_sample(batch_size)

    def sample(self, *, batch_size: int | None = None) -> SACFlowSequenceBatch:
        """Sample float32 sequences with the existing reward/mask semantics."""

        return self.replay.sample(batch_size=batch_size)

    def state_dict(self) -> Mapping[str, object]:
        """Return collection identity, current shard, cadence, and replay/RNG state."""

        return {"schema_version": 1, "collection_hash": self.collection_hash, "index": self.index, "replace_interval": self.replace_interval, "replay": self.replay.state_dict()}

    def load_state_dict(self, state: Mapping[str, object], artifacts: Mapping[str, Path] | None = None) -> None:
        """Restore source cursor and exact sampler/online append state."""

        index, replay = state.get("index"), state.get("replay")
        if state.get("schema_version") != 1 or state.get("collection_hash") != self.collection_hash or state.get("replace_interval") != self.replace_interval or not isinstance(index, int) or not 0 <= index < len(self.paths) or not isinstance(replay, Mapping):
            raise ValueError("incompatible rotating source checkpoint.")
        self.replay.close()
        self.replay = self._open(index)
        self.index = index
        self.replay.load_state_dict(replay, artifacts)

    def artifact_paths(self) -> Mapping[str, Path]:
        """Return current online replay append artifacts."""

        return self.replay.artifact_paths()

    def close(self) -> None:
        """Flush/release current online mappings; read-only source is reclaimed."""

        self.replay.close()
