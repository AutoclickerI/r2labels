"""Check foreground discovery on PHercParis4 and on an independent finite grid."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from fixtures import Chunks, SHAPE, registration_files
from r2labels import Registration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from foreground import cover, find


def check_grid():
    labels = np.full((6, 8, 7), 255, np.uint8)
    labels[1, 1, 2] = labels[4, 2, 0] = labels[3, 7, 6] = 0
    shape = (3, 4, 5)
    reg = Registration(np.array([[1., 0, 0, -2], [0, 1, 0, -1], [0, 0, 1, -1]]))
    starts = list(cover((0, 0, 0), (8, 10, 11), shape))
    assert len(starts) == len(set(starts)) == 27
    seen = set()
    for start in starts:
        seen.update(tuple(a+b for a, b in zip(start, u)) for u in np.ndindex(shape))
    assert seen == set(np.ndindex(8, 10, 11))
    hits = {h.start_zyx: h for h in find(reg, labels, starts, shape, lambda x: x == 0)}
    for start in starts:
        pts = []
        valid = 0
        for u in np.ndindex(shape):
            p = tuple(a + b for a, b in zip(start, u))
            q = tuple(x - y for x, y in zip(p, (1, 1, 2)))
            if all(0 <= a < n for a, n in zip(q, labels.shape)):
                valid += 1
                if labels[q] == 0:
                    pts.append(p)
        assert (start in hits) == bool(pts)
        if pts:
            h = hits[start]
            assert h.low_zyx == tuple(np.min(pts, axis=0))
            assert h.high_zyx == tuple(np.max(pts, axis=0) + 1)
            assert h.selected_count == len(pts) and h.valid_count == valid
    print("All 27 crops and all half-open boxes checked, including valid zeros and padding.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("enable assertions")
    check_grid()
    _, first, last = registration_files(args.cache)
    warp = Registration.load(first).then(Registration.load(last))
    records = [json.loads(x) for x in (ROOT / "evidence/fibers.jsonl").read_text().splitlines()]
    starts = [tuple(r["start_xyz"][::-1]) for r in records]
    assert len(starts) == 60 == len(set(starts))
    hits = list(find(warp, Chunks(args.cache, "labels"), starts, SHAPE, lambda x: x > 0))
    expected = [(i, r) for i, r in enumerate(records) if r["foreground"]]
    with args.out.open("x") as out:
        for h, (i, r) in zip(hits, expected, strict=True):
            assert h.start_zyx == starts[i]
            assert (h.valid_count, h.selected_count) == (r["valid"], r["foreground"])
            assert all(a <= u < v <= a+n for a, u, v, n in
                       zip(starts[i], h.low_zyx, h.high_zyx, SHAPE))
            print(json.dumps(dict(i=i, **asdict(h))), file=out)
    print(len(hits), "crops with foreground out of", len(starts),
          "and", sum(h.selected_count for h in hits), "positive samples")


if __name__ == "__main__":
    main()
