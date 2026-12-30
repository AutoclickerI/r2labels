"""Export one ready-to-use label crop, optionally with the native image."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .registration import Registration


def _open(name):
    if name.endswith(".npy"):
        return np.load(name, mmap_mode="r", allow_pickle=False)
    try:
        import zarr
    except ImportError as exc:
        raise RuntimeError("install r2labels[zarr] to open Zarr arrays") from exc
    return zarr.open_array(name, mode="r")


def _read_map(path):
    data = path.read_bytes()
    return Registration.from_dict(json.loads(data)), hashlib.sha256(data).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="r2labels", description="Pull categorical labels onto a native ZYX crop."
    )
    p.add_argument("transform", type=Path, help="local moving-to-fixed transform.json")
    p.add_argument("labels", help="3-D label array (.npy or Zarr array path)")
    p.add_argument("output", type=Path, help="new .npz file")
    p.add_argument("--start", nargs=3, type=int, required=True, metavar=("Z", "Y", "X"))
    p.add_argument("--shape", nargs=3, type=int, required=True, metavar=("Z", "Y", "X"))
    p.add_argument("--step", nargs=3, type=int, default=[1, 1, 1], metavar=("Z", "Y", "X"))
    p.add_argument("--image", help="also export the native image at these coordinates")
    p.add_argument("--inverse", action="store_true", help="sample using the stored reverse map")
    p.add_argument("--then", type=Path, help="additional affine transform into the label frame")
    p.add_argument("--fill", type=int, default=0, help="value outside the label volume")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error(f"output already exists at {args.output}")
    if min(args.shape) <= 0 or min(args.step) <= 0:
        p.error("shape and step must be positive")

    reg, fingerprint = _read_map(args.transform)
    if args.inverse:
        reg = reg.inverse()
    result = dict(transform_sha256=fingerprint, inverse=args.inverse,
                  start_zyx=args.start, step_zyx=args.step)
    if args.then is not None:
        second, result["then_sha256"] = _read_map(args.then)
        reg = reg.then(second)
    if args.image is not None:
        image = _open(args.image)
        if len(image.shape) != 3:
            p.error("a 3-D image array is required")
        slices = []
        for a, n, s, d in zip(args.start, args.shape, args.step, image.shape):
            end = a + (n - 1) * s + 1
            if a < 0 or end > d:
                p.error("requested patch extends outside the native image")
            slices.append(slice(a, end, s))
        result["image"] = np.asarray(image[tuple(slices)])
        if result["image"].shape != tuple(args.shape):
            p.error("source returned a partial image crop")

    patch = reg.read(_open(args.labels), args.start, args.shape,
                     step_zyx=args.step, fill=args.fill)
    with args.output.open("xb") as f:
        np.savez_compressed(f, labels=patch.values, valid=patch.valid, **result)
    print(f"Wrote {args.output}. {int(patch.valid.sum())}/{patch.valid.size} in bounds.")


if __name__ == "__main__":
    main()
