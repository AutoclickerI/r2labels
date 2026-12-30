"""Independent comparisons with the original registration pipeline and public CT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from volreg.cores import deformable, transform_io

from fixtures import POINTS, SHAPE, Chunks, NativeCT, digest, registration_files
from r2labels import Registration


def load(path):
    m = transform_io.read_transform_json(str(path))[0][:3]
    spline = json.loads(path.read_bytes())["deformation"]
    return Registration.load(path), deformable.correction_from_json(m, spline)


def apply(f, x):
    return np.concatenate([f.apply(x[i:i + 4096]) for i in range(0, len(x), 4096)])


def nearest(x):
    low = np.floor(x)
    return (low + (x - low >= .5)).astype(np.int64)


def linear(m, x):
    return x @ m[:, :3].T + m[:, 3]


def direct_labels(array, xyz):
    zyx = xyz[:, ::-1]
    valid = np.all((zyx >= 0) & (zyx < array.shape), axis=1)
    result = np.zeros(len(zyx), dtype=np.uint8)
    if valid.any():
        points = zyx[valid]
        lo = points.min(axis=0)
        hi = points.max(axis=0) + 1
        sub = array[tuple(slice(a, b) for a, b in zip(lo, hi))]
        result[valid] = sub[tuple((points - lo).T)]
    return result.reshape(SHAPE), valid.reshape(SHAPE)


def check_addresses(reg, start, truth):
    got = reg.addresses(start[::-1], SHAPE)
    np.testing.assert_array_equal(got.reshape(-1, 3), truth[:, ::-1])
    return digest(truth)


def address_cases(reader, original, xyz):
    centres = np.asarray(POINTS["issue"] + POINTS["august"])
    back = original.inverted()
    mapped = back.apply(centres)
    delta = np.linalg.norm(mapped - linear(back.matrix, centres), axis=1)
    np.testing.assert_allclose(reader.inverse().points_xyz(centres), mapped, atol=1e-9, rtol=1e-13)
    for i, start in enumerate(nearest(mapped) - [32, 32, 16]):
        points = start + xyz
        full = apply(original, points)
        truth = nearest(full)
        np.testing.assert_array_equal(truth, np.floor(full + .5).astype(np.int64))
        flat = nearest(linear(original.matrix, points))
        yield dict(i=i, start_xyz=start.tolist(), n=len(points),
                   distance=float(delta[i]), address=check_addresses(reader, start, truth),
                   affine_misses=int(np.any(truth != flat, axis=1).sum()))


def lookup_cases(reader, original, last, xyz, cache, bank):
    labels, ct = Chunks(cache, "labels"), NativeCT(cache)
    post = transform_io.read_transform_json(str(last))[0][:3]
    chained = reader.then(Registration.load(last))
    starts = nearest(original.inverted().apply(np.asarray(POINTS["paris"]))) - [32, 32, 16]
    for i, start in enumerate(starts):
        points = start + xyz
        moving = apply(original, points)
        shifted = nearest(linear(post, linear(original.matrix, points)))
        early = nearest(linear(post, nearest(moving)))
        full = nearest(linear(post, moving))
        truth, mask = direct_labels(labels, full)
        old, old_mask = direct_labels(labels, shifted)
        twice, twice_mask = direct_labels(labels, early)
        got = chained.read(labels, start[::-1], SHAPE)
        np.testing.assert_array_equal(got.valid, mask)
        np.testing.assert_array_equal(got.values, truth)
        image = ct.crop(i, start[::-1])
        bank.append(np.stack([image, old, got.values, twice, mask]))
        yield dict(i=i, start_xyz=start.tolist(), n=len(points),
                   valid=int(mask.sum()), foreground=int(np.count_nonzero(truth)),
                   affine_labels=int(np.sum(mask & old_mask & (truth != old))),
                   two_rounds=int(np.sum(mask & twice_mask & (truth != twice))),
                   affine_addresses=int(np.sum(np.any(full != shifted, axis=1))),
                   early_addresses=int(np.sum(np.any(full != early, axis=1))),
                   address=check_addresses(chained, start, full), labels=digest(truth),
                   valid_mask=digest(mask), image=digest(image))


def ct_block(volume, xyz):
    zyx = xyz[:, ::-1]
    lo = np.floor(zyx.min(axis=0)).astype(int)
    hi = np.floor(zyx.max(axis=0)).astype(int) + 2
    slab = volume[tuple(slice(a, b) for a, b in zip(lo, hi))]
    return ndimage.map_coordinates(slab.astype(np.float32), (zyx - lo).T, order=1,
                                   prefilter=False, mode="constant", cval=np.nan).reshape(16, 48, 48)


def scan_cases(reader, original, cache, bank):
    a, b = Chunks(cache, "ct0"), Chunks(cache, "ct1")
    inv, back = reader.inverse(), original.inverted()
    offsets = np.indices((16, 48, 48), dtype=float)[::-1].reshape(3, -1).T - [24, 24, 8]
    for i, origin in enumerate(POINTS["issue"]):
        p = offsets + origin
        nonlinear = inv.points_xyz(p)
        np.testing.assert_allclose(nonlinear, apply(back, p), rtol=1e-13, atol=1e-9)
        # Native centers of level-2 pixels on this pyramid are 4*j+1.5.
        images = np.stack([ct_block(a, p), ct_block(b, (linear(back.matrix, p) - 1.5) / 4),
                           ct_block(b, (nonlinear - 1.5) / 4)])
        bank.append(images)
        mask = ndimage.binary_erosion(np.all(np.isfinite(images) & (images > 0), axis=0),
                                      iterations=2)
        norms = []
        for array in images:
            filtered = ndimage.gaussian_filter(np.nan_to_num(array.astype(float)), sigma=.9)
            norms.append(np.linalg.norm(np.gradient(filtered), axis=0)[mask])
        affine, stored = np.corrcoef(norms)[0, 1:]
        yield dict(i=i, xyz=origin, support=int(mask.sum()), affine=float(affine),
                   stored=float(stored), difference=float(stored - affine))


def write(folder, name, cases):
    rows = []
    with (folder / (name + ".jsonl")).open("x") as stream:
        for row in cases:
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    grid = np.indices(SHAPE, dtype=float)[::-1].reshape(3, -1).T.copy()
    issue, paris, last = registration_files(args.cache)
    m, original = load(issue)
    a = write(args.out, "addresses", address_cases(m, original, grid))
    print("PHerc0841", sum(r["n"] for r in a), "addresses", sum(r["affine_misses"] for r in a),
          "affine misses", flush=True)
    label_bank, ct_bank = [], []
    b = write(args.out, "fibers", lookup_cases(*load(paris), last, grid, args.cache, label_bank))
    print("PHercParis4", {k: sum(r[k] for r in b) for k in
                          ("n", "valid", "foreground", "affine_labels", "two_rounds")}, flush=True)
    c = write(args.out, "alignment", scan_cases(m, original, args.cache, ct_bank))
    diff = np.array([r["difference"] for r in c])
    print("PHerc0841", np.sum(diff > 0), "of", len(diff), "improved. Median change", np.median(diff))
    np.savez_compressed(args.out / "views.npz", paris=np.stack(label_bank), august=np.stack(ct_bank))


if __name__ == "__main__":
    main()
