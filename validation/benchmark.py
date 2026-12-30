"""Reproduce a paired round using local, already decoded data and the public maps."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
from volreg.cores import transform_io

import r2labels
from r2labels import _grid, sampling
from fixtures import POINTS, SHAPE, Chunks, digest, registration_files
from replay import apply, linear, load, nearest


class Resident:
    """Resident label region for this one patch. All three methods read identical bytes."""

    dtype = np.dtype(np.uint8)

    def __init__(self, labels, xyz):
        self.shape = labels.shape
        points = xyz[:, ::-1]
        points = points[((points >= 0) & (points < self.shape)).all(axis=1)]
        self.region = None
        if len(points):
            self.base = points.min(axis=0)
            stops = points.max(axis=0) + 1
            self.region = labels[tuple(slice(a, b) for a, b in zip(self.base, stops))]

    def __getitem__(self, spans):
        if self.region is None:
            raise ValueError("invalid crop unexpectedly read a label")
        local = []
        for s, a, n in zip(spans, self.base, self.region.shape):
            if s.start < a or s.stop > a + n:
                raise ValueError("unverified label address")
            local.append(slice(s.start - a, s.stop - a))
        return self.region[tuple(local)]


class Controls:
    """Direct evaluator and an independent C++ implementation of the #3213 tangent method."""

    def __init__(self, original, so, post=None):
        self.full = original
        self.post = post
        self.grid = np.indices(SHAPE, dtype=float)[::-1].reshape(3, -1).T.copy()
        self.step = np.ones(3)
        spline = original.spline
        self.n = len(spline.control)
        m, a, w = original.matrix, spline.affine, spline.weights
        if post is not None:
            m = post[:, :3] @ m
            m[:, 3] += post[:, 3]
            a = a @ post[:, :3].T
            w = w @ post[:, :3].T
        self.params = np.concatenate(([spline.scale], spline.centre, m.ravel(), a.ravel(),
                                      np.column_stack((spline.control, w)).ravel())).astype(float)
        assert len(self.params) == 28 + 6 * self.n
        self.native = so.sample
        self.native.restype = ct.c_longlong
        self.native.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p,
                                ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p]

    def direct(self, xyz):
        y = apply(self.full, xyz)
        return nearest(y if self.post is None else linear(self.post, y))

    def addresses(self, start, method):
        if method == "volreg":
            return self.direct(self.grid + start)
        assert method == "tangent"
        out = np.empty((len(self.grid), 3), dtype=np.int64)
        retry = np.empty(len(self.grid), dtype=np.int64)
        n = self.native(self.params.ctypes.data, self.n, start.ctypes.data, self.step.ctypes.data,
                        *SHAPE[::-1], out.ctypes.data, retry.ctypes.data)
        if n:
            selected = retry[:n]
            out[selected] = self.direct(start + self.grid[selected])
        return out


def get_cases(cache, lib):
    a, b, last = registration_files(cache)
    reader, original = load(a)
    paris, old = load(b)
    last_matrix = transform_io.read_transform_json(str(last))[0][:3]
    paris = paris.then(r2labels.Registration.load(last))
    controls = [Controls(original, lib), Controls(old, lib, last_matrix)]
    sources = []
    evidence = Path(__file__).resolve().parents[1] / "evidence"
    grids, fibers = [[json.loads(s) for s in (evidence / f"{name}.jsonl").read_text().splitlines()]
                     for name in ("addresses", "fibers")]
    labels = Chunks(cache, "labels")
    for r in fibers:
        ref = controls[1].direct(controls[1].grid + r["start_xyz"])
        assert digest(ref) == r["address"]
        sources.append(Resident(labels, ref))
    return (reader, paris), controls, (grids, fibers), sources, original.inverted()


def one_pass(cache, lib, output, order):
    # All transforms are parsed once. The paired methods see the same inputs.
    readers, controls, cases, sources, inverse = get_cases(cache, lib)
    inv = readers[0].inverse()
    grid = np.indices((16, 48, 48), dtype=float)[::-1].reshape(3, -1).T.copy() - [24, 24, 8]
    with output.open("x", buffering=1) as log:
        def measure(method, task, i, status):
            if task < 2:
                row = cases[task][i]
                start = np.array(row["start_xyz"], dtype=np.float64)
                pos = tuple(row["start_xyz"][::-1])
            else:
                points = grid + POINTS["issue"][i]

            begin = clock()
            if task == 2:
                coords = inv.points_xyz(points) if method == "reader" else apply(inverse, points)
            elif task == 0:
                if method == "reader":
                    x = readers[0].addresses(pos, SHAPE)
                else:
                    x = controls[0].addresses(start, method)
            elif method == "reader":
                patch = readers[1].read(sources[i], pos, SHAPE)
                data, mask = patch.values, patch.valid
            else:
                a = controls[1].addresses(start, method)
                data, mask = sampling._gather(sources[i], sources[i].shape,
                                               np.ascontiguousarray(a[:, ::-1]), sources[i].dtype, 0)
            duration = clock() - begin
            if task == 2:
                signature = digest(coords)
            elif task == 0:
                signature = digest(x.reshape(-1, 3)[:, ::-1] if method == "reader" else x)
                assert signature == row["address"]
            else:
                signature = [digest(data), digest(mask)]
                assert signature == [row["labels"], row["valid_mask"]]
            print(json.dumps([method, task, i, status, duration, signature]), file=log)
            return duration, signature

        print("order", order, "shape", SHAPE, flush=True)
        truth = {}
        for task, size in enumerate([115, 60, 48]):
            for method in order:
                if task == 2 and method == "tangent":
                    continue  # the first-order algorithm certifies discrete addresses only
                for i in range(2):
                    measure(method, task, i, "warmup")
                total = 0
                for i in range(size):
                    duration, signature = measure(method, task, i, "measured")
                    assert truth.setdefault((task, i), signature) == signature
                    total += duration
                print(method, task, size, round(total / 1e6, 4), "ms", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("--round", dest="round_id", type=int, choices=range(6), required=True)
    args = p.parse_args()
    if not __debug__:
        p.error("checks require assertions")
    for path in (args.reference, Path(_grid.__file__)):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    order = list(itertools.permutations(["volreg", "tangent", "reader"]))[args.round_id]
    one_pass(args.cache, ct.CDLL(str(args.reference.resolve())), args.trace, order)


if __name__ == "__main__":
    main()
