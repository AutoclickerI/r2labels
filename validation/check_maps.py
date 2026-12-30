"""Compare the installed reader with the unmodified registration pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from r2labels import Registration

ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
LIST = Path(__file__).with_name("maps.sha256")
AFTER = np.array([[.01, -.23, 0, 20.5], [.019, .17, .07, 130.1], [.2, 0, .33, 19.75]])


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def locations(folder):
    for row in LIST.read_text().splitlines():
        checksum, key = row.split()
        path = folder / checksum
        if not path.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            with urlopen(ROOT + key, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"published data changed at {key}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"unexpected cached map at {path}")
        yield path, key


def reference(matrix, record, reverse, x):
    from volreg.cores import deformable

    if record is None:
        m = deformable.invert_matrix(matrix) if reverse else matrix
        return x @ m[:, :3].T + m[:, 3]
    f = deformable.correction_from_json(matrix, record)
    if reverse:
        f = f.inverted()
    batch = max(1, (2 << 20) // len(f.spline.control))
    return np.concatenate([f.apply(x[i:i + batch]) for i in range(0, len(x), batch)])


class Field:
    """Procedural categorical volume for checking gather semantics, not accuracy on CT."""

    shape = (65533, 44001, 39583)
    dtype = np.dtype("uint16")

    def __getitem__(self, selection):
        shape = tuple(s.stop - s.start for s in selection)
        if min(shape) < 1 or math.prod(shape) * 2 > 8 * 1024**2:
            raise ValueError("unbounded or empty source read")
        z, y, x = np.ix_(*(np.arange(s.start, s.stop) for s in selection))
        return ((47 * z - 31 * y + 89 * x) % 65536).astype(self.dtype)


def trial(path, key, rng):
    from volreg.cores import transform_io

    raw = json.loads(path.read_bytes())
    matrix = transform_io.read_transform_json(str(path))[0][:3]
    record = raw.get("deformation")
    forward = Registration.load(path)
    for reverse in (False, True):
        reg = forward.inverse() if reverse else forward
        source = raw["fixed_landmarks" if reverse else "moving_landmarks"]
        if record is not None:
            source = (record["inverse"] if reverse else record)["control_points"]
        ctr = (np.array(source[rng.integers(len(source))]) if source
               else rng.uniform(1000, 10000, size=3))
        shape = tuple(map(int, rng.integers([1, 3, 15], [5, 14, 94])))
        jitter = rng.integers(-33, 34, size=3)
        origins = [np.rint(ctr[::-1]).astype(np.int64) - np.array(shape) // 2,
                   np.rint(ctr[::-1]).astype(np.int64) + jitter,
                   rng.integers(-70, 100, size=3)]
        steps = [(1, 1, 1), (3, 2, 1), (2, 1, 4)]
        shapes = [shape, (3, 6, 67), (1, 7, 13)]
        for case, (start, size, step) in enumerate(zip(origins, shapes, steps)):
            mapping = reg.then(Registration(AFTER)) if case == 1 else reg
            lattice = np.indices(size, dtype=np.int64).reshape(3, -1).T
            xyz = np.asarray((start + lattice * step)[:, ::-1], dtype=float, order="C")
            full = reference(matrix, record, reverse, xyz)
            if case == 1:
                full = full @ AFTER[:, :3].T + AFTER[:, 3]
            # Spatial ties at a half integer choose the upper voxel.
            low = np.floor(full)
            truth = (low + (full - low >= .5)).astype(np.int64)[:, ::-1]
            actual = mapping.points_xyz(xyz)
            np.testing.assert_allclose(actual, full, atol=1e-9, rtol=1e-13)
            predicted = mapping.addresses(start, size, step_zyx=step)
            np.testing.assert_array_equal(predicted.reshape(-1, 3), truth)
            source_array = Field()
            valid = np.all((truth >= 0) & (truth < source_array.shape), axis=1)
            expected = np.full(len(truth), 11, dtype=np.uint16)
            z, y, x = truth[valid].T
            expected[valid] = (47 * z - 31 * y + 89 * x) % 65536
            got = mapping.read(source_array, start, size, step_zyx=step, fill=11)
            np.testing.assert_array_equal(got.valid.ravel(), valid)
            np.testing.assert_array_equal(got.values.ravel(), expected)
            yield dict(key=key, inverse=reverse, case=case, n=len(xyz),
                       start=start.tolist(), shape=size, step=step,
                       max_error=float(np.abs(actual - full).max()),
                       valid=int(valid.sum()), address_sha=sha(truth),
                       label_sha=sha(expected), mask_sha=sha(valid))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--seed", required=True, type=int)
    args = p.parse_args()
    rng = np.random.Generator(np.random.PCG64(args.seed))
    rows = []
    with args.report.open("x", buffering=1) as out:
        for path, key in locations(args.cache):
            for row in trial(path, key, rng):
                print(json.dumps(row), file=out)
                rows.append(row)
    if len(rows) != 46 * 2 * 3:
        sys.exit("incomplete catalog")
    print(len(rows), "trials", sum(r["n"] for r in rows), "addresses",
          sum(r["valid"] for r in rows), "valid", max(r["max_error"] for r in rows),
          "max absolute coordinate error")


if __name__ == "__main__":
    main()
