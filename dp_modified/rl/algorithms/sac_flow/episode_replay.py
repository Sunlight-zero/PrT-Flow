"""Mix episode-safe static windows and online-ring windows by legal starts."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np

from dp_modified.core.numpy_types import NumpyArray
from dp_modified.data.offline_transitions import OfflineTransitionSource, sha256_file
from dp_modified.rl.algorithms.sac_flow.online_replay import OnlineSequenceReplay
from dp_modified.rl.algorithms.sac_flow.replay_batch import SACFlowSequenceBatch, _concatenate_batches
from dp_modified.rl.algorithms.sac_flow.source_sampling import (
    _episode_safe_starts, _make_episode_safe_source_batch, _resolve_observation_key, _source_reader,
)


class EpisodeSafeSourceReplay:
    """Episode-safe static source mixed with an episode-safe online ring."""

    def __init__(
        self,
        source: OfflineTransitionSource,
        *,
        horizon: int,
        discount: float,
        batch_size: int,
        dataset_proportion: float,
        buffer_size: int,
        run_dir: str | Path,
        seed: int = 0,
        observation_key: str | None = None,
    ) -> None:
        """Index legal source windows and create the run-local online replay."""

        if source.manifest.metadata.get("sequence_semantics") != "episode_safe":
            raise ValueError("EpisodeSafeSourceReplay requires sequence_semantics='episode_safe'.")
        self.source = source
        self.observation_key = _resolve_observation_key(source, observation_key)
        self.horizon = int(horizon)
        self.discount = float(discount)
        self.batch_size = int(batch_size)
        self.prefix_count = int(len(source) * dataset_proportion)
        if self.horizon <= 0 or self.prefix_count < self.horizon:
            raise ValueError("episode-safe source prefix is shorter than the horizon.")
        self.valid_source_starts = _episode_safe_starts(source, self.prefix_count, self.horizon)
        self.manifest_hash = (
            sha256_file(source.manifest_path)
            if source.manifest_path is not None
            else hashlib.sha256(
                json.dumps(source.manifest.to_dict(), sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        )
        self.rng = np.random.default_rng(seed)
        self.online = OnlineSequenceReplay(
            observation_dim=int(source.observations[self.observation_key].shape[1]),
            action_dim=int(source.actions.shape[1]),
            horizon=horizon,
            discount=discount,
            batch_size=batch_size,
            capacity=buffer_size,
            run_dir=run_dir,
            seed=seed + 1,
        )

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
        """Append one online transition to the episode-safe ring."""

        return self.online.add_transition(
            observation=observation,
            action=action,
            reward=reward,
            mask=mask,
            terminal=terminal,
            next_observation=next_observation,
            trajectory_id=trajectory_id,
        )

    def can_sample(self, batch_size: int) -> bool:
        """Return whether either source or online storage can supply a batch."""

        return batch_size > 0 and (self.valid_source_starts.size > 0 or self.online.can_sample(batch_size))

    def sample(self, *, batch_size: int | None = None) -> SACFlowSequenceBatch:
        """Sample source/online windows in proportion to their legal starts."""

        requested = self.batch_size if batch_size is None else int(batch_size)
        if requested <= 0:
            raise ValueError("episode-safe sample batch_size must be positive.")
        online_count = 0
        if self.online.can_sample(requested):
            online_starts = self.online.valid_start_count
            source_starts = int(self.valid_source_starts.size)
            online_probability = online_starts / (source_starts + online_starts)
            online_count = int(self.rng.binomial(requested, online_probability))
        source_count = requested - online_count
        batches: list[SACFlowSequenceBatch] = []
        if source_count > 0:
            starts = self.rng.choice(self.valid_source_starts, size=source_count, replace=True)
            physical = starts[:, None] + np.arange(self.horizon, dtype=np.int64)[None, :]
            batch = _make_episode_safe_source_batch(
                _source_reader,
                physical,
                self.source,
                self.prefix_count,
                self.discount,
            )
            batches.append(batch)
        if online_count > 0:
            batches.append(self.online.sample(batch_size=online_count))
        return batches[0] if len(batches) == 1 else _concatenate_batches(batches)

    def state_dict(self) -> dict[str, object]:
        """Return source identity, mixing RNG, and online ring state."""

        return {
            "schema_version": 1,
            "manifest_hash": self.manifest_hash,
            "horizon": self.horizon,
            "prefix_count": self.prefix_count,
            "rng_state": self.rng.bit_generator.state,
            "online": self.online.state_dict(),
        }

    def load_state_dict(
        self,
        state: Mapping[str, object],
        artifacts: Mapping[str, Path] | None = None,
    ) -> None:
        """Restore source/mixing metadata and the online artifact unit.

        Args:
            state: Serialized source identity, mixing RNG and online ring state.
            artifacts: Optional checkpoint-owned immutable online files.
        Returns:
            None. A changed source/transform identity fails before replay load.
        """

        if state.get("schema_version") != 1 or state.get("manifest_hash") != self.manifest_hash:
            raise ValueError(
                "episode-safe SAC-Flow source checkpoint is incompatible: source manifest or "
                "transition transform changed; current transform="
                f"{self.source.manifest.metadata.get('transition_transform_version', 'native')!r}. "
                "Use a new data pipeline when changing transition semantics."
            )
        if state.get("horizon") != self.horizon or state.get("prefix_count") != self.prefix_count:
            raise ValueError("episode-safe SAC-Flow source dimensions are incompatible.")
        rng_state = state.get("rng_state")
        online_state = state.get("online")
        if not isinstance(rng_state, Mapping) or not isinstance(online_state, Mapping):
            raise ValueError("episode-safe SAC-Flow checkpoint is missing RNG/online state.")
        self.online.load_state_dict(online_state, artifacts=artifacts)
        self.rng.bit_generator.state = dict(rng_state)

    def artifact_paths(self) -> Mapping[str, Path]:
        """Return the online ring artifacts; static source remains manifest-owned."""

        return self.online.artifact_paths()

    def close(self) -> None:
        """Flush and release the owned online ring mappings."""

        self.online.close()
