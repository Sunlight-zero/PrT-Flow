"""Deterministic random seeding for imitation-learning runs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
import random

import numpy as np
import torch


MAX_SEED = 2**32 - 1


def validate_seed(seed: int, *, name: str = "seed") -> int:
    """Validate and return one cross-library random seed.

    Args:
        seed: Integer shared by Python, NumPy, PyTorch CPU, and CUDA RNGs.
        name: Configuration label included in validation errors.

    Returns:
        The validated integer in the inclusive range ``[0, 2**32 - 1]``.
    """

    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"{name} must be an integer in [0, {MAX_SEED}], got {seed!r}.")
    return seed


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed process-global Python, NumPy, PyTorch CPU, and CUDA generators.

    Args:
        seed: Validated root seed used before dataset and model construction.
        deterministic: Whether PyTorch must reject nondeterministic kernels and
            configure deterministic cuDNN/cuBLAS behavior.

    Returns:
        ``None`` after all process-global RNGs have been reset.
    """

    validated = validate_seed(seed, name="trainer.seed")
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    random.seed(validated)
    np.random.seed(validated)
    torch.manual_seed(validated)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(validated)


def derive_seed(root_seed: int, *, stream: int, epoch: int) -> int:
    """Derive a deterministic per-stream, per-epoch DataLoader seed.

    Args:
        root_seed: Validated IL run seed.
        stream: Non-negative stream identity, separating train and validation.
        epoch: Zero-based non-negative epoch index.

    Returns:
        A stable PyTorch generator seed independent of model initialization RNG
        consumption. The result stays inside NumPy's cross-library seed range.
    """

    validated = validate_seed(root_seed, name="trainer.seed")
    if stream < 0 or epoch < 0:
        raise ValueError(f"stream and epoch must be non-negative, got stream={stream}, epoch={epoch}.")
    return (validated + 1_000_003 * stream + 97_409 * epoch) % (MAX_SEED + 1)


@contextmanager
def preserve_rng_state() -> Iterator[None]:
    """Restore Python, NumPy, Torch CPU and active CUDA RNG states on exit."""

    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


__all__ = ["MAX_SEED", "derive_seed", "preserve_rng_state", "seed_everything", "validate_seed"]
