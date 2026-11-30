"""Retryable close operations shared by SAC-Flow replay storage owners."""

from __future__ import annotations

from dp_modified.core.numpy_types import NumpyMemmap


def _close_memmap(array: NumpyMemmap) -> None:
    """Flush and close one NumPy memmap's operating-system mapping.

    Args:
        array: Writable replay mapping with arbitrary numeric dtype and shape.

    Returns:
        ``None`` after dirty pages are flushed and the backing mapping closes.
    """

    mapping = getattr(array, "_mmap", None)
    if bool(getattr(mapping, "closed", False)):
        return
    array.flush()
    close = getattr(mapping, "close", None)
    if callable(close):
        close()



def _close_owned_memmaps(arrays: dict[str, NumpyMemmap]) -> None:
    """Close mappings one by one and release only successfully closed ownership.

    Args:
        arrays: Mutable named ownership table. Successfully closed entries are
            removed immediately; a failing and every unvisited entry remain
            available for a later retry.

    Returns:
        ``None`` after every mapping has closed and the table is empty.
    """

    for name in tuple(arrays):
        _close_memmap(arrays[name])
        del arrays[name]
