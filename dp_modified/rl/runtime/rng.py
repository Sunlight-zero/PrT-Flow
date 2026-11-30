"""Global RNG snapshots, evaluation isolation, and transactional restoration."""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

from dp_modified.core.checkpoint_types import NumpyRandomState, PythonRandomState, RLGlobalRNGStatePayload


@dataclass(frozen=True)
class _StagedGlobalRNGState:
    """Fully validated cloned global RNG payload awaiting transactional commit."""

    python: PythonRandomState
    numpy: NumpyRandomState
    torch_cpu: torch.Tensor
    cuda: tuple[torch.Tensor, ...] | None



def seed_everything(seed: int) -> None:
    """Seed process-global generators used by environments and shared code."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



def _rng_state_dict() -> RLGlobalRNGStatePayload:
    """Capture global Python, NumPy, Torch CPU, and CUDA RNG states."""

    return RLGlobalRNGStatePayload(
        python=random.getstate(),
        numpy=cast(NumpyRandomState, np.random.get_state()),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )



@contextmanager
def _preserve_global_rng_for_evaluation() -> Iterator[None]:
    """Restore process-global RNG streams after an evaluator call.

    Evaluation environments may seed or consume Python, NumPy, or Torch
    generators while constructing episodes.  The snapshot covers the
    optional collector suspend/resume hooks as well as the evaluator itself,
    so evaluation cadence cannot change the subsequent training stream.  The
    restoration runs on both successful and exceptional evaluation paths.

    Yields:
        ``None`` while the evaluation lifecycle is allowed to consume RNG.
    """

    state = _rng_state_dict()
    try:
        yield
    finally:
        _commit_global_rng_state(_parse_global_rng_state_for_runtime(state))



def _parse_global_rng_state_for_runtime(state: object) -> _StagedGlobalRNGState:
    """Purely validate and clone Python, NumPy, Torch CPU, and CUDA RNG state."""

    prefix = "RL full-state checkpoint rng_states"
    if not isinstance(state, Mapping) or set(state) != {"python", "numpy", "torch", "cuda"}:
        raise ValueError(f"{prefix}.root is incompatible: keys must be exact.")
    python_state = state["python"]
    fresh_python = random.Random().getstate()
    if not isinstance(python_state, tuple) or len(python_state) != 3:
        raise ValueError(f"{prefix}.python is incompatible: expected 3-tuple.")
    version, internal, cached = python_state
    if version != fresh_python[0] or not isinstance(internal, tuple) or len(internal) != len(fresh_python[1]):
        raise ValueError(f"{prefix}.python is incompatible: version/internal shape.")
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > 0xFFFFFFFF for value in internal):
        raise ValueError(f"{prefix}.python.internal is incompatible: invalid word.")
    if cached is not None and (isinstance(cached, bool) or not isinstance(cached, float) or not math.isfinite(cached)):
        raise ValueError(f"{prefix}.python.cached_gaussian is incompatible.")
    staged_python = cast(PythonRandomState, copy.deepcopy(python_state))
    try:
        python_probe = random.Random()
        python_probe.setstate(staged_python)
        if python_probe.getstate() != staged_python:
            raise ValueError("round-trip mismatch")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{prefix}.python is incompatible: {error}.") from error

    numpy_state = state["numpy"]
    if not isinstance(numpy_state, tuple) or len(numpy_state) != 5:
        raise ValueError(f"{prefix}.numpy is incompatible: expected 5-tuple.")
    engine, keys, position, has_gauss, cached_gauss = numpy_state
    if engine != "MT19937" or not isinstance(keys, np.ndarray) or keys.dtype != np.uint32 or keys.shape != (624,) or not keys.flags.c_contiguous:
        raise ValueError(f"{prefix}.numpy.keys is incompatible.")
    if not isinstance(position, int) or isinstance(position, bool) or not 0 <= position <= 624:
        raise ValueError(f"{prefix}.numpy.position is incompatible.")
    if not isinstance(has_gauss, int) or isinstance(has_gauss, bool) or has_gauss not in {0, 1}:
        raise ValueError(f"{prefix}.numpy.has_gauss is incompatible.")
    if isinstance(cached_gauss, bool) or not isinstance(cached_gauss, (int, float)) or not math.isfinite(float(cached_gauss)):
        raise ValueError(f"{prefix}.numpy.cached_gaussian is incompatible.")
    staged_numpy = cast(
        NumpyRandomState,
        (engine, keys.copy(), position, has_gauss, float(cached_gauss)),
    )
    try:
        numpy_probe = np.random.RandomState()
        numpy_probe.set_state(staged_numpy)
        numpy_readback = cast(NumpyRandomState, numpy_probe.get_state())
        if (
            numpy_readback[0] != staged_numpy[0]
            or not np.array_equal(numpy_readback[1], staged_numpy[1])
            or numpy_readback[2:] != staged_numpy[2:]
        ):
            raise ValueError("round-trip mismatch")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{prefix}.numpy is incompatible: {error}.") from error

    torch_state = state["torch"]
    expected_cpu_count = torch.Generator(device="cpu").get_state().numel()
    if not isinstance(torch_state, torch.Tensor) or torch_state.device.type != "cpu" or torch_state.dtype != torch.uint8 or torch_state.ndim != 1 or torch_state.numel() != expected_cpu_count or not torch_state.is_contiguous():
        raise ValueError(f"{prefix}.torch is incompatible: expected contiguous CPU uint8 RNG bytes.")
    staged_torch = torch_state.clone()
    try:
        cpu_probe = torch.Generator(device="cpu")
        cpu_probe.set_state(staged_torch)
        if not torch.equal(cpu_probe.get_state(), staged_torch):
            raise ValueError("round-trip mismatch")
    except RuntimeError as error:
        raise ValueError(f"{prefix}.torch is incompatible: {error}.") from error

    cuda_state = state["cuda"]
    staged_cuda: tuple[torch.Tensor, ...] | None
    if not torch.cuda.is_available():
        if cuda_state is not None:
            raise ValueError(f"{prefix}.cuda is incompatible: CUDA unavailable requires null.")
        staged_cuda = None
    else:
        if not isinstance(cuda_state, list) or len(cuda_state) != torch.cuda.device_count():
            raise ValueError(f"{prefix}.cuda is incompatible: device count mismatch.")
        values: list[torch.Tensor] = []
        for index, value in enumerate(cuda_state):
            expected = torch.Generator(device=f"cuda:{index}").get_state().numel()
            if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype != torch.uint8 or value.ndim != 1 or value.numel() != expected or not value.is_contiguous():
                raise ValueError(f"{prefix}.cuda[{index}] is incompatible.")
            clone = value.clone()
            try:
                probe = torch.Generator(device=f"cuda:{index}")
                probe.set_state(clone)
                if not torch.equal(probe.get_state(), clone):
                    raise ValueError("round-trip mismatch")
            except (RuntimeError, ValueError) as error:
                raise ValueError(f"{prefix}.cuda[{index}] is incompatible: {error}.") from error
            values.append(clone)
        staged_cuda = tuple(values)
    return _StagedGlobalRNGState(staged_python, staged_numpy, staged_torch, staged_cuda)



def _commit_global_rng_state(staged: _StagedGlobalRNGState) -> None:
    """Transactionally install a staged global RNG payload or restore all state."""

    before = _rng_state_dict()
    try:
        random.setstate(staged.python)
        np.random.set_state(staged.numpy)
        torch.set_rng_state(staged.torch_cpu)
        if staged.cuda is not None:
            torch.cuda.set_rng_state_all(list(staged.cuda))
        installed = _rng_state_dict()
        expected = RLGlobalRNGStatePayload(
            python=staged.python,
            numpy=staged.numpy,
            torch=staged.torch_cpu,
            cuda=None if staged.cuda is None else list(staged.cuda),
        )
        if not _rng_state_payload_equal(expected, installed):
            raise RuntimeError("global RNG commit read-back mismatch")
    except BaseException as error:
        try:
            random.setstate(before["python"])
            np.random.set_state(before["numpy"])
            torch.set_rng_state(before["torch"])
            if before["cuda"] is not None:
                torch.cuda.set_rng_state_all(before["cuda"])
            if not _rng_state_payload_equal(before, _rng_state_dict()):
                raise RuntimeError("global RNG rollback read-back mismatch")
        except BaseException as rollback_error:
            raise RuntimeError(
                "global RNG commit failed and transactional rollback also failed"
            ) from rollback_error
        raise RuntimeError("global RNG commit failed; previous state was restored") from error



def _rng_state_payload_equal(
    left: RLGlobalRNGStatePayload,
    right: RLGlobalRNGStatePayload,
) -> bool:
    """Return exact equality for the four heterogeneous global RNG families."""

    if left["python"] != right["python"]:
        return False
    left_numpy = left["numpy"]
    right_numpy = right["numpy"]
    if (
        left_numpy[0] != right_numpy[0]
        or not np.array_equal(left_numpy[1], right_numpy[1])
        or left_numpy[2:] != right_numpy[2:]
        or not torch.equal(left["torch"], right["torch"])
    ):
        return False
    left_cuda = left["cuda"]
    right_cuda = right["cuda"]
    if left_cuda is None or right_cuda is None:
        return left_cuda is None and right_cuda is None
    return len(left_cuda) == len(right_cuda) and all(
        torch.equal(a, b) for a, b in zip(left_cuda, right_cuda, strict=True)
    )
