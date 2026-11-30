"""Shared NumPy array annotations for dtype-agnostic external data."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


NumpyScalar = np.float32 | np.float64 | np.int32 | np.int64 | np.uint8 | np.uint32 | np.bool_
NumpyArray = npt.NDArray[NumpyScalar]
NumpyFloat32Array = npt.NDArray[np.float32]
NumpyUInt32Array = npt.NDArray[np.uint32]
NumpyMemmap = np.memmap[tuple[int, ...], np.dtype[NumpyScalar]]


__all__ = ["NumpyArray", "NumpyFloat32Array", "NumpyMemmap", "NumpyScalar", "NumpyUInt32Array"]
