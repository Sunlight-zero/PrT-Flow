"""Reusable TorchRL replay storage and episode-safe sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import torch

from tensordict import TensorDictBase
from torchrl.data import LazyMemmapStorage, LazyTensorStorage, TensorDictReplayBuffer
from torchrl.data.replay_buffers.samplers import RandomSampler, SliceSampler


StorageType = Literal["tensor", "memmap"]
ReplaySamplerType = Literal["random", "sequence"]


@dataclass(frozen=True)
class ReplayBufferOptions:
    """Storage and sampling options owned by an algorithm builder."""

    capacity: int
    batch_size: int
    storage: StorageType = "tensor"
    sampler: ReplaySamplerType = "random"
    sequence_length: int | None = None
    directory: Path | None = None


class CanonicalReplayBuffer:
    """Wrap TorchRL storage while preserving singleton canonical marker shapes."""

    def __init__(self, buffer: TensorDictReplayBuffer) -> None:
        """Store one TorchRL backend whose sampler sees squeezed markers.

        Args:
            buffer: Configured TorchRL replay backend.
        """

        self._buffer = buffer
        self._sampler = getattr(buffer, "_sampler", None)

    def extend(self, batch: TensorDictBase) -> None:
        """Append canonical transitions after backend-only marker squeezing.

        Args:
            batch: TensorDict with batch shape ``(B,)`` and canonical marker
                leaves shaped ``(B,1)``.
        """

        backend_batch = batch.clone()
        for name in ("trajectory_id", "step_in_trajectory"):
            key = ("collector", name)
            value = backend_batch.get(key, None)
            if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[-1] == 1:
                backend_batch.set(key, value.squeeze(-1))
        self._buffer.extend(backend_batch)

    def sample(self, batch_size: int | None = None) -> TensorDictBase:
        """Sample from TorchRL storage and restore canonical marker shape.

        Args:
            batch_size: Optional backend sample-size override.

        Returns:
            Sample whose trajectory marker leaves retain a final singleton
            dimension.
        """

        sample = self._buffer.sample(batch_size=batch_size)
        for name in ("trajectory_id", "step_in_trajectory"):
            key = ("collector", name)
            value = sample.get(key, None)
            if isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(sample.batch_size):
                sample.set(key, value.unsqueeze(-1))
        return sample

    def state_dict(self) -> dict[str, object]:
        """Return the underlying TorchRL replay state.

        Returns:
            Serializable backend storage and sampler state.
        """

        return cast(dict[str, object], self._buffer.state_dict())

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore the underlying replay state.

        Args:
            state: State produced by :meth:`state_dict`.
        """

        self._buffer.load_state_dict(state)

    def __len__(self) -> int:
        """Return the number of stored transitions."""

        return len(self._buffer)


class ReplayBufferFactory:
    """Build a reusable off-policy or episode-safe sequence pipeline."""

    @staticmethod
    def build(options: ReplayBufferOptions) -> CanonicalReplayBuffer:
        """Construct a configured replay buffer with strict option checks.

        Args:
            options: Capacity, batch size, storage, sampler, and optional
                sequence/memmap settings.

        Returns:
            Canonical wrapper around a configured TorchRL replay buffer.
        """

        if options.capacity <= 0 or options.batch_size <= 0:
            raise ValueError("replay capacity and batch_size must be positive.")
        if options.sampler == "sequence" and (options.sequence_length is None or options.sequence_length <= 0):
            raise ValueError("sequence replay requires a positive sequence_length.")
        if options.storage == "tensor":
            storage = LazyTensorStorage(options.capacity)
        elif options.storage == "memmap":
            if options.directory is None:
                raise ValueError("memmap replay requires an explicit directory.")
            options.directory.mkdir(parents=True, exist_ok=True)
            storage = LazyMemmapStorage(options.capacity, scratch_dir=str(options.directory), existsok=True)
        else:
            raise ValueError(f"unsupported replay storage {options.storage!r}.")
        if options.sampler == "random":
            sampler = RandomSampler()
        else:
            sampler = SliceSampler(
                slice_len=options.sequence_length,
                end_key=("next", "done"),
                traj_key=("collector", "trajectory_id"),
                truncated_key=("next", "truncated"),
                strict_length=True,
            )
        configured_batch_size = (
            options.batch_size * int(options.sequence_length)
            if options.sampler == "sequence" and options.sequence_length is not None
            else options.batch_size
        )
        return CanonicalReplayBuffer(TensorDictReplayBuffer(storage=storage, sampler=sampler, batch_size=configured_batch_size))


def sample_replay(buffer: CanonicalReplayBuffer, *, batch_size: int | None = None) -> TensorDictBase:
    """Sample and reshape one configured replay batch.

    Args:
        buffer: Canonical random or sequence replay buffer.
        batch_size: Optional backend sample-size override.

    Returns:
        Random batch ``(B,)`` or sequence batch ``(B,H)`` with canonical
        marker dimensions.
    """

    sample = buffer.sample(batch_size=batch_size)
    sampler = getattr(buffer, "_sampler", None)
    sequence_length = getattr(sampler, "slice_len", None)
    if isinstance(sequence_length, int) and sequence_length > 0:
        if len(sample.batch_size) != 1 or sample.batch_size[0] % sequence_length != 0:
            raise ValueError(f"unexpected sequence replay batch size {sample.batch_size}.")
        sample = sample.reshape(sample.batch_size[0] // sequence_length, sequence_length)
        for name in ("trajectory_id", "step_in_trajectory"):
            key = ("collector", name)
            value = sample.get(key, None)
            if isinstance(value, torch.Tensor) and value.ndim == 2:
                sample.set(key, value.unsqueeze(-1))
    return sample
