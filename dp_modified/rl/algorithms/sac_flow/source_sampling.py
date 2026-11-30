"""Static-source sampling under physical or episode-safe sequence semantics.

The physical source path preserves the upstream cumulative-field arithmetic and
RNG stream. Episode-safe sources index legal starts once and retain bootstrap
masks separately from episode boundaries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import torch

from dp_modified.core.numpy_types import NumpyArray
from dp_modified.data.offline_transitions import OfflineTransitionSource
from dp_modified.rl.algorithms.sac_flow.options import SourceSequenceBoundary
from dp_modified.rl.algorithms.sac_flow.replay_batch import SACFlowSequenceBatch


class SourceSequenceSampler:
    """Sample static windows according to the source's sequence semantics."""

    def __init__(
        self,
        source: OfflineTransitionSource,
        *,
        horizon: int,
        discount: float,
        batch_size: int,
        dataset_proportion: float = 1.0,
        seed: int = 0,
        observation_key: str | None = None,
        source_sequence_boundary: SourceSequenceBoundary = "episode_end",
    ) -> None:
        """Configure a prefix-bounded sampler.

        Args:
            source: Prepared float32 transition arrays.
            horizon: Number of physical transitions in one sampled window.
            discount: Discount used in cumulative prefix rewards.
            batch_size: Number of windows sampled per call.
            dataset_proportion: Prefix proportion applied after preparation.
            seed: NumPy generator seed owned by this sampler.
            observation_key: Source observation field, inferred for singleton sources.
            source_sequence_boundary: Static physical window boundary rule.
                ``episode_end`` uses terminated or truncated; ``terminated_only``
                ignores source timeouts. Episode-safe windows always retain both.

        Returns:
            A sampler that preserves physical-source windows or indexes legal
            episode-safe windows once, according to source metadata.
        """

        if horizon <= 0 or batch_size <= 0:
            raise ValueError("SAC-Flow horizon and batch_size must be positive.")
        if not 0.0 < discount <= 1.0:
            raise ValueError("SAC-Flow discount must be in (0,1].")
        if not 0.0 < dataset_proportion <= 1.0:
            raise ValueError("dataset_proportion must be in (0,1].")
        if source_sequence_boundary not in {"episode_end", "terminated_only"}:
            raise ValueError("source_sequence_boundary must be episode_end or terminated_only.")
        prefix_count = int(len(source) * dataset_proportion)
        if prefix_count < horizon:
            raise ValueError(
                f"offline source prefix has {prefix_count} transitions, but horizon={horizon}."
            )
        self.source = source
        self.observation_key = _resolve_observation_key(source, observation_key)
        self.horizon = int(horizon)
        self.discount = float(discount)
        self.batch_size = int(batch_size)
        self.prefix_count = prefix_count
        self.source_sequence_boundary = source_sequence_boundary
        self.rng = np.random.default_rng(seed)
        self.valid_source_starts = (
            _episode_safe_starts(source, prefix_count, self.horizon)
            if source.manifest.metadata.get("sequence_semantics") == "episode_safe"
            else None
        )

    def sample(self, *, batch_size: int | None = None) -> SACFlowSequenceBatch:
        """Sample windows under the source's declared boundary contract.

        Args:
            batch_size: Optional positive override for this sample call.

        Returns:
            A validated ``SACFlowSequenceBatch`` with float32 tensors on CPU.
        """

        requested = self.batch_size if batch_size is None else int(batch_size)
        if requested <= 0:
            raise ValueError("sample batch_size must be positive.")
        if self.valid_source_starts is not None:
            starts = self.rng.choice(self.valid_source_starts, size=requested, replace=True)
            physical = starts[:, None] + np.arange(self.horizon, dtype=np.int64)[None, :]
            return _make_episode_safe_source_batch(
                self._read_source, physical, self.source, self.prefix_count, self.discount,
            )
        starts = self.rng.integers(0, self.prefix_count - self.horizon + 1, size=requested)
        physical = starts[:, None] + np.arange(self.horizon, dtype=np.int64)[None, :]
        return _make_sequence_batch(self._read_source, physical, self.source, self.prefix_count, self.discount)

    def state_dict(self) -> dict[str, object]:
        """Return sampler metadata, boundary rule, and NumPy RNG resume state.

        Returns:
            Schema-1 mapping with fixed sampling parameters and RNG state.
        """

        return {
            "schema_version": 1,
            "prefix_count": self.prefix_count,
            "horizon": self.horizon,
            "discount": self.discount,
            "batch_size": self.batch_size,
            "source_sequence_boundary": self.source_sequence_boundary,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore sampler metadata and reject incompatible source settings.

        Args:
            state: Sampler metadata and NumPy RNG state. An omitted boundary
                field denotes the default episode-end rule of existing states.

        Returns:
            None after validation and RNG restoration. A changed boundary rule
            raises ValueError before RNG state is changed.
        """

        if state.get("schema_version") != 1:
            raise ValueError("unsupported SAC-Flow source sampler state schema.")
        for name, expected in (("prefix_count", self.prefix_count), ("horizon", self.horizon), ("batch_size", self.batch_size)):
            value = state.get(name)
            if not isinstance(value, int) or value != expected:
                raise ValueError(f"SAC-Flow sampler state {name!r} is incompatible: {value!r} != {expected!r}.")
        discount = state.get("discount")
        if not isinstance(discount, (float, int)) or float(discount) != self.discount:
            raise ValueError("SAC-Flow sampler discount state is incompatible.")
        if state.get("source_sequence_boundary", "episode_end") != self.source_sequence_boundary:
            raise ValueError("SAC-Flow sampler source_sequence_boundary state is incompatible.")
        rng_state = state.get("rng_state")
        if not isinstance(rng_state, Mapping):
            raise ValueError("SAC-Flow sampler state is missing NumPy RNG state.")
        self.rng.bit_generator.state = dict(rng_state)

    def _read_source(self, physical: NumpyArray, source: OfflineTransitionSource, limit: int) -> dict[str, NumpyArray]:
        """Read sampled source rows, keeping episode boundaries apart from masks.

        Args:
            physical: Int64 physical indices ``(B,H)`` selected by the sampler.
            source: Prepared primitive transition source.
            limit: Exclusive prefix bound already applied to sampled indices.

        Returns:
            Float32 source fields with scalar fields ``(B,H)``. Episode-safe
            windows always use termination or truncation boundaries; physical
            windows use the configured boundary rule. Bootstrap masks retain
            the source's independent continuing-task semantics.
        """

        del limit
        terminals = source.terminated[physical]
        if self.valid_source_starts is not None or self.source_sequence_boundary == "episode_end":
            terminals = terminals | source.truncated[physical]
        return {
            "observations": np.asarray(source.observations[self.observation_key][physical]),
            "actions": np.asarray(source.actions[physical]),
            "rewards": np.asarray(source.rewards[physical]),
            "masks": np.asarray(source.bootstrap_masks[physical]),
            "terminals": np.asarray(
                terminals,
                dtype=np.float32,
            ),
            "next_observations": np.asarray(source.next_observations[self.observation_key][physical]),
        }



def _make_sequence_batch(
    reader: Callable[[NumpyArray, OfflineTransitionSource, int], dict[str, NumpyArray]],
    physical: NumpyArray,
    source: OfflineTransitionSource,
    limit: int,
    discount: float,
    *,
    next_action_indices: NumpyArray | None = None,
) -> SACFlowSequenceBatch:
    """Build cumulative author fields from a physical-index reader.

    Args:
        reader: Supplies float32 observations/actions and scalar source fields.
        physical: Int64 source window indices (B,H).
        source: Prepared source whose fields are read by reader.
        limit: Exclusive readable source-prefix bound.
        discount: Primitive reward discount used in cumulative fields.
        next_action_indices: Optional int64 (B,H) successor-action indices with
            episode boundaries already applied; None preserves physical successors.
    Returns:
        Float32 CPU sequence batch; shape/field meanings follow SACFlowSequenceBatch.
    """

    fields = reader(physical, source, limit)
    batch_size, horizon = physical.shape
    raw_rewards = np.asarray(fields["rewards"], dtype=np.float32)
    raw_masks = np.asarray(fields["masks"], dtype=np.float32)
    raw_terminals = np.asarray(fields["terminals"], dtype=np.float32)
    rewards = np.zeros((batch_size, horizon), dtype=np.float32)
    masks = np.ones((batch_size, horizon), dtype=np.float32)
    terminals = np.zeros((batch_size, horizon), dtype=np.float32)
    valid = np.ones((batch_size, horizon), dtype=np.float32)
    rewards[:, 0] = raw_rewards[:, 0]
    masks[:, 0] = raw_masks[:, 0]
    terminals[:, 0] = raw_terminals[:, 0]
    discount_powers = np.asarray(discount ** np.arange(horizon), dtype=np.float32)
    for index in range(1, horizon):
        rewards[:, index] = rewards[:, index - 1] + raw_rewards[:, index] * discount_powers[index]
        masks[:, index] = np.minimum(masks[:, index - 1], raw_masks[:, index])
        terminals[:, index] = np.maximum(terminals[:, index - 1], raw_terminals[:, index])
        valid[:, index] = 1.0 - terminals[:, index - 1]
    if next_action_indices is None:
        all_indices = physical.reshape(-1)
        next_action_indices = np.minimum(all_indices + 1, max(limit - 1, 0)).reshape(batch_size, horizon)
    next_actions = reader(next_action_indices, source, limit)["actions"]
    return SACFlowSequenceBatch(
        observations=torch.from_numpy(np.asarray(fields["observations"][:, 0], dtype=np.float32).copy()),
        full_observations=torch.from_numpy(np.asarray(fields["observations"], dtype=np.float32).copy()),
        actions=torch.from_numpy(np.asarray(fields["actions"], dtype=np.float32).copy()),
        rewards=torch.from_numpy(rewards),
        masks=torch.from_numpy(masks),
        terminals=torch.from_numpy(terminals),
        valid=torch.from_numpy(valid),
        next_observations=torch.from_numpy(np.asarray(fields["next_observations"], dtype=np.float32).copy()),
        next_actions=torch.from_numpy(np.asarray(next_actions, dtype=np.float32).copy()),
    )



def _episode_safe_starts(source: OfflineTransitionSource, limit: int, horizon: int) -> NumpyArray:
    """Index windows that never cross a termination or truncation boundary.

    Args:
        source: Validated transitions with boolean ``terminated/truncated (N,)``.
        limit: Exclusive source-prefix bound.
        horizon: Positive number of transitions per window.

    Returns:
        Int64 physical start indices ``(S,)``. A boundary may be the final row
        of a window; prefix sums make indexing linear in source length.
    """

    boundaries = np.logical_or(source.terminated[:limit], source.truncated[:limit])
    counts = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(boundaries, dtype=np.int64)))
    starts = np.arange(limit - horizon + 1, dtype=np.int64)
    legal = starts[counts[starts + horizon - 1] == counts[starts]]
    if legal.size == 0:
        raise ValueError("episode-safe source has no legal horizon windows.")
    return np.asarray(legal, dtype=np.int64)



def _make_episode_safe_source_batch(
    reader: Callable[[NumpyArray, OfflineTransitionSource, int], dict[str, NumpyArray]],
    physical: NumpyArray,
    source: OfflineTransitionSource,
    limit: int,
    discount: float,
) -> SACFlowSequenceBatch:
    """Build a source batch without borrowing actions from the next episode.

    Args:
        reader: Source reader whose terminals include both boundary flags.
        physical: Legal int64 source windows ``(B,H)``.
        source: Validated one-step source, including bootstrap masks.
        limit: Exclusive source-prefix bound.
        discount: Discount used for cumulative prefix rewards.

    Returns:
        Float32 CPU batch. At either boundary or the prefix end, next action
        repeats the current action; truncation keeps its original bootstrap
        mask and next observation.
    """

    boundary = source.terminated[physical] | source.truncated[physical] | (physical + 1 >= limit)
    next_action_indices = np.where(boundary, physical, physical + 1)
    return _make_sequence_batch(reader, physical, source, limit, discount,
                                next_action_indices=next_action_indices)



def _source_reader(
    physical: NumpyArray,
    source: OfflineTransitionSource,
    limit: int,
) -> dict[str, NumpyArray]:
    """Read source fields at physical ``(B,H)`` indices."""

    del limit
    observation_key = _resolve_observation_key(source, None)
    return {
        "observations": np.asarray(source.observations[observation_key][physical]),
        "actions": np.asarray(source.actions[physical]),
        "rewards": np.asarray(source.rewards[physical]),
        "masks": np.asarray(source.bootstrap_masks[physical]),
        "terminals": np.asarray(source.terminated[physical] | source.truncated[physical], dtype=np.float32),
        "next_observations": np.asarray(source.next_observations[observation_key][physical]),
    }



def _resolve_observation_key(source: OfflineTransitionSource, requested: str | None) -> str:
    """Resolve the configured singleton low-dimensional source field."""

    fields = tuple(source.observations)
    key = requested if requested is not None else (fields[0] if len(fields) == 1 else None)
    if key is None or key not in source.observations or len(source.observations) != 1:
        raise ValueError("SAC-Flow requires one configured singleton observation field.")
    value = source.observations[key]
    if value.ndim != 2:
        raise ValueError("SAC-Flow singleton observation field must be flat (N,D).")
    return key
