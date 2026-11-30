"""Shared process execution settings for IL/RL training and evaluation."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch._dynamo


RUNTIME_EXECUTION_KEYS: frozenset[str] = frozenset({
    "trainer.allow_tf32", "trainer.num_threads", "trainer.num_interop_threads",
    "trainer.dynamo_cache_size_limit",
})


@dataclass(frozen=True)
class RuntimeExecutionOptions:
    """Process controls; every omitted value preserves the existing environment.

    Attributes:
        allow_tf32: Optional CUDA matmul and cuDNN TF32 permission.
        num_threads: Optional positive Torch intra-operation CPU thread count.
        num_interop_threads: Optional positive Torch inter-operation thread count.
        dynamo_cache_size_limit: Optional positive per-code-object Dynamo cache
            limit. This changes compiler capacity, not model mathematics.
    """

    allow_tf32: bool | None = None
    num_threads: int | None = None
    num_interop_threads: int | None = None
    dynamo_cache_size_limit: int | None = None


def _optional_positive_integer(trainer: Mapping[str, object], key: str) -> int | None:
    """Parse one nullable thread/cache count.

    Args:
        trainer: Raw shared trainer section.
        key: Owned execution option name inside that section.
    Returns:
        A positive integer or None; booleans and other scalars are rejected.
    """
    value = trainer.get(key)
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"trainer.{key} must be a positive integer or null.")
    return value


def parse_execution_options(config: Mapping[str, object]) -> RuntimeExecutionOptions:
    """Read process controls without modifying Torch or the input config.

    Args:
        config: Resolved config with optional trainer execution fields. Other
            trainer fields remain owned by their optimization/runtime parsers.
    Returns:
        Immutable validated options; omission/null keeps each existing setting.
    """
    trainer = config.get("trainer")
    if trainer is None:
        trainer = {}
    if not isinstance(trainer, Mapping):
        raise ValueError("trainer must be a mapping.")
    allow_tf32 = trainer.get("allow_tf32")
    if allow_tf32 is not None and not isinstance(allow_tf32, bool):
        raise ValueError("trainer.allow_tf32 must be a boolean or null.")
    return RuntimeExecutionOptions(
        allow_tf32=allow_tf32,
        num_threads=_optional_positive_integer(trainer, "num_threads"),
        num_interop_threads=_optional_positive_integer(trainer, "num_interop_threads"),
        dynamo_cache_size_limit=_optional_positive_integer(trainer, "dynamo_cache_size_limit"),
    )


def configure_execution(options: RuntimeExecutionOptions) -> None:
    """Apply explicit settings before model construction or compilation.

    Args:
        options: Parsed process controls. Reapplying the current inter-operation
            count is a no-op; changing a locked Torch pool raises a clear error.
    Returns:
        None after applying requested settings, without allocating CUDA tensors
        or changing config, model parameters, optimizer state, or random seeds.
    """
    interop = options.num_interop_threads
    if interop is not None and interop != torch.get_num_interop_threads():
        try:
            torch.set_num_interop_threads(interop)
        except RuntimeError as error:
            raise RuntimeError(
                f"Cannot apply trainer.num_interop_threads={interop}: Torch's inter-operation "
                f"pool is already initialized with {torch.get_num_interop_threads()} threads. "
                "Start a fresh process with the requested setting."
            ) from error
    if options.num_threads is not None and options.num_threads != torch.get_num_threads():
        torch.set_num_threads(options.num_threads)
    if options.dynamo_cache_size_limit is not None:
        torch._dynamo.config.cache_size_limit = options.dynamo_cache_size_limit
    if options.allow_tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = options.allow_tf32
        torch.backends.cudnn.allow_tf32 = options.allow_tf32
