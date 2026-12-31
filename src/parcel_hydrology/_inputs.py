"""Convert external data to validated numerical arrays at the input boundary."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

Floats = NDArray[np.float64]
Indices = NDArray[np.int64]


def values(
    data: ArrayLike, name: str, *, size: int | None = None, positive: bool = False
) -> Floats:
    """Copy a vector of physical quantities, expanding a uniform value if requested.

    Args:
        data: Values in the units of the calling model.
        name: Field name for errors.
        size: Required number of entries. Only fields with a size accept a scalar.
        positive: Whether zero must also be excluded.

    Returns:
        Read-only nonnegative float64 values, independent of the input.

    Raises:
        ValueError: For non-real, nonfinite, out-of-range or misaligned data.
    """
    raw = np.asarray(data)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    if size is not None and raw.ndim == 0:
        result = np.full(size, raw.item(), dtype=np.float64)
    else:
        result = np.array(raw, dtype=np.float64, copy=True, order="C")
    if result.ndim != 1 or (size is not None and result.size != size):
        raise ValueError(
            f"{name} must be a vector"
            + (f" of length {size}" if size is not None else "")
        )
    if (
        not np.isfinite(result).all()
        or (result < 0).any()
        or (positive and (result == 0).any())
    ):
        bound = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {bound}")
    result.flags.writeable = False
    return result


def indices(data: ArrayLike, name: str, *, size: int | None = None) -> Indices:
    """Copy integer indices without silently rounding floats or wrapping negatives.

    Args:
        data: Zero-based indices.
        name: Field name for errors.
        size: Required number of entries, if already known.

    Returns:
        A read-only integer vector. An empty list represents no connections.

    Raises:
        ValueError: If dimensions, length or index types are invalid.
    """
    raw = np.asarray(data)
    if raw.ndim != 1 or (size is not None and raw.size != size):
        raise ValueError(f"{name} must have one index per entry")
    if raw.size and (
        raw.dtype.kind not in "iu"
        or (raw < 0).any()
        or raw.max().item() > np.iinfo(np.int64).max
    ):
        raise ValueError(f"{name} must contain nonnegative integer indices")
    result = np.array(raw, dtype=np.int64, copy=True, order="C")
    result.flags.writeable = False
    return result
