"""Bounded pulling from a ZYX array. No source-wide coordinate field."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod
from operator import index

import numpy as np

from . import _grid


@dataclass(frozen=True, slots=True, eq=False)
class Patch:
    """Values in the original dtype and a Boolean mask of in-grid addresses."""

    values: np.ndarray
    valid: np.ndarray


def _triple(value, name):
    try:
        z, y, x = value
        if any(isinstance(k, (bool, np.bool_)) for k in (z, y, x)):
            raise TypeError
        return index(z), index(y), index(x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain three integers in ZYX order") from exc


def _request(start, shape, step):
    start = _triple(start, "start_zyx")
    shape = _triple(shape, "shape_zyx")
    step = _triple(step, "step_zyx")
    if min(shape) < 1 or min(step) < 1:
        raise ValueError("shape and step must be positive")
    for a, n, s in zip(start, shape, step):
        if abs(a) + n * s >= 2**52:
            raise ValueError("grid exceeds exact double-precision integer range")
    if prod(shape) > np.iinfo(np.intp).max // 24:
        raise ValueError("output shape is too large")
    return start, shape, step


def _tiles(start, shape, step):
    # Up to 6 MiB of candidate indices. Tile size bounds scratch memory
    # independently of the requested output size.
    for at in product(*(range(0, n, 64) for n in shape)):
        size = tuple(min(n - i, 64) for n, i in zip(shape, at))
        pos = tuple(a + i * s for a, i, s in zip(start, at, step))
        where = tuple(slice(i, i + n) for i, n in zip(at, size))
        yield where, pos, size


def _nearest(x):
    # floor(x + .5) moves the immediate predecessor of .5 across a tie.
    if np.any(x < -(2**63)) or np.any(x >= 2**63):
        raise OverflowError("mapped coordinate exceeds int64")
    low = np.floor(x)
    return low.astype(np.int64) + (x - low >= 0.5)


def _indices(reg, start, shape, step):
    n = prod(shape)
    if reg._packed is not None:
        values, unsafe = _grid.addresses(reg._packed, start[::-1], step[::-1], shape[::-1])
        a = np.frombuffer(values, dtype=np.int64).reshape(3, n).T
        bad = np.frombuffer(unsafe, dtype=np.uint32)
    else:
        a = np.empty((3, n), dtype=np.int64).T
        bad = np.arange(n, dtype=np.uint32)
    if len(bad):
        # Inputs here are always integer lattice indices, including at
        # negative origins. There is no clamping or intermediate rounding.
        for k in range(0, len(bad), 65536):
            take = bad[k:k + 65536]
            off = np.column_stack(np.unravel_index(take, shape))
            xyz = (start + off * step)[:, ::-1]
            a[take] = _nearest(reg.points_xyz(xyz))[:, ::-1]
    return a


def addresses(reg, start, shape, step):
    start, shape, step = _request(start, shape, step)
    if max(shape) <= 64:
        return _indices(reg, start, shape, step).reshape(shape + (3,))
    result = np.empty(shape + (3,), dtype=np.int64)
    for where, origin, size in _tiles(start, shape, step):
        result[where] = _indices(reg, origin, size, step).reshape(size + (3,))
    return result


def _gather(src, extent, a, dtype, fill):
    # An oblique or very sparse transform can make the source box huge.
    # Bound the size of each read without asking the source for point indexing.
    low, high = _grid.bounds(a, extent)
    size = tuple(b - c for b, c in zip(high, low))
    if min(size) <= 0:
        return np.full(len(a), fill, dtype), np.zeros(len(a), dtype=bool)
    if prod(size) * dtype.itemsize > 8 * 1024**2:
        middle = len(a) // 2
        left = _gather(src, extent, a[:middle], dtype, fill)
        right = _gather(src, extent, a[middle:], dtype, fill)
        return tuple(np.concatenate(parts) for parts in zip(left, right))

    slab = np.asarray(src[tuple(slice(i, j) for i, j in zip(low, high))])
    if slab.shape != size or slab.dtype != dtype:
        raise ValueError("source changed shape or dtype during the read")
    values, mask = _grid.gather(a, low, size, slab.tobytes(), dtype.itemsize)
    values = np.frombuffer(values, dtype=dtype)
    valid = np.frombuffer(mask, dtype=np.bool_)
    if fill:
        values[~valid] = fill
    return values, valid


def read(reg, labels, start, shape, step, fill):
    start, shape, step = _request(start, shape, step)
    extent = _triple(labels.shape, "source shape")
    dtype = np.dtype(labels.dtype)
    if dtype.kind not in "biu" or dtype.itemsize not in (1, 2, 4, 8):
        raise TypeError("labels must have Boolean or integer dtype")
    if min(extent) < 0 or max(extent) > 2**63 - 1:
        raise ValueError("invalid source shape")
    fill = index(fill)
    limits = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
    if not limits[0] <= fill <= limits[1]:
        raise ValueError(f"fill is outside the range of {dtype}")

    if min(extent) == 0:
        return Patch(np.full(shape, fill, dtype), np.zeros(shape, dtype=bool))
    if max(shape) <= 64:
        a = _indices(reg, start, shape, step)
        data, valid = _gather(labels, extent, a, dtype, fill)
        return Patch(data.reshape(shape), valid.reshape(shape))
    out = np.empty(shape, dtype=dtype)
    domain = np.empty(shape, dtype=np.bool_)
    for where, origin, size in _tiles(start, shape, step):
        a = _indices(reg, origin, size, step)
        data, valid = _gather(labels, extent, a, dtype, fill)
        out[where] = data.reshape(size)
        domain[where] = valid.reshape(size)
    return Patch(out, domain)
