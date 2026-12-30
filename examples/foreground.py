"""Find foreground crops and tight image-grid boxes without reading the CT."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from operator import index

import numpy as np


@dataclass(frozen=True)
class Hit:
    start_zyx: tuple[int, int, int]
    valid_count: int
    selected_count: int
    low_zyx: tuple[int, int, int]
    high_zyx: tuple[int, int, int]


def cover(low_zyx, high_zyx, shape_zyx):
    """Cover a half-open image region by full-size crops. Edge crops may overlap."""
    axes = []
    triples = zip(low_zyx, high_zyx, shape_zyx, strict=True)
    for lo, hi, n in triples:
        lo, hi, n = index(lo), index(hi), index(n)
        if lo < 0 or n <= 0 or hi - lo < n:
            raise ValueError("the region must fit at least one whole crop")
        starts = list(range(lo, hi - n + 1, n))
        if starts[-1] != hi - n:
            starts.append(hi - n)
        axes.append(starts)
    if len(axes) != 3:
        raise ValueError("expected three dimensions")
    return product(*axes)


def find(warp, labels, starts_zyx, shape_zyx, select):
    """Read each given grid once. Yield matches with image-space bounds [low, high).

    Supply a vectorized predicate for the wanted classes. Geometry is
    checked independently, even when selecting a class equal to the fill.
    Starts refer to the native CT and must belong to the user's split.
    """
    for start in starts_zyx:
        start = tuple(map(index, start))
        patch = warp.read(labels, start, shape_zyx)
        selected = np.asarray(select(patch.values))
        if selected.dtype != np.bool_ or selected.shape != patch.valid.shape:
            raise ValueError("select must return one Boolean per label")
        mask = selected & patch.valid
        count = int(mask.sum())
        if not count:
            continue
        bounds = []
        for i, a in enumerate(start):
            keep = np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != i)))
            bounds.append((a + int(keep[0]), a + int(keep[-1]) + 1))
        low, high = zip(*bounds)
        yield Hit(start, int(patch.valid.sum()), count, low, high)
