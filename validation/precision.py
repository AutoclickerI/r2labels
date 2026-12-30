"""Compare the raw distances and every continuous CT coordinate to independent float64 outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from fixtures import POINTS, digest, registration_files
from replay import apply, load
from r2labels import _grid


def compare(actual, truth):
    a, b = np.asarray(actual), np.asarray(truth)
    if (a.dtype != np.float64 or b.dtype != np.float64 or a.shape != b.shape
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("two finite binary64 arrays of matching shape required")

    def rank(x):
        bits = x.view(np.uint64)
        sign = np.uint64(1 << 63)
        return np.where(x < 0, np.uint64(0) - bits, bits | sign)

    x, y = rank(a), rank(b)
    gap = np.maximum(x, y) - np.minimum(x, y)
    return dict(n=a.size, changed_bits=int(np.count_nonzero(a.view(np.uint64) != b.view(np.uint64))),
                max_ulp=int(gap.max(initial=0)), actual=digest(a), reference=digest(b))


def test_meter():
    x = np.array([-1., 0., 1.])
    assert compare(x, np.nextafter(x, np.inf))["max_ulp"] == 1
    assert compare(x, np.nextafter(x, -np.inf))["max_ulp"] == 1
    assert compare(np.array([-0.]), np.array([0.]))["changed_bits"] == 1
    assert compare(np.array([-0.]), np.array([0.]))["max_ulp"] == 0


def verify(cache):
    m, old = load(next(registration_files(cache)))
    inverse, ref = m.inverse(), old.inverted()
    grid = np.indices((16, 48, 48), dtype=float)[::-1].reshape(3, -1).T.copy() - [24, 24, 8]
    for i, center in enumerate(POINTS["issue"]):
        x = grid + center
        yield dict(case="CT", index=i, **compare(inverse.points_xyz(x), apply(ref, x)))

    rng = np.random.Generator(np.random.PCG64(752311236))
    for i, (n, k) in enumerate(((1, 1), (2, 3), (33, 15), (128, 256), (239, 9860))):
        left = rng.normal(size=(n, 3))
        right = rng.normal(size=(k, 3))
        right[0] = left[0]
        if k > 1:
            right[1] = np.nextafter(left[0], -np.inf)
        actual = np.empty((n, k))
        _grid.radial(left, right.T.copy(), actual)
        yield dict(case="distance", index=i, **compare(actual, -cdist(left, right)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("enable assertions")
    test_meter()
    print("Native SHA-256", hashlib.sha256(Path(_grid.__file__).read_bytes()).hexdigest())
    rows = []
    with args.output.open("x") as f:
        for row in verify(args.cache):
            print(json.dumps(row), file=f)
            rows.append(row)
    for case in ("CT", "distance"):
        group = [r for r in rows if r["case"] == case]
        print(case, len(group), "sets", sum(r["n"] for r in group), "values",
              sum(r["changed_bits"] for r in group), "changed", max(r["max_ulp"] for r in group), "max ULP")
    if any(r["changed_bits"] for r in rows):
        raise SystemExit("inspect the recorded differences")


if __name__ == "__main__":
    main()
