"""A reproducible cross-frame training example on public PHercParis4 data.

Run in the Villa environment with vc_reader and r2labels installed. The
output contains the native CT, the categorical labels and an in-bounds mask.
Only the chunks covering the requested crops are read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from vc_reader.reader import open_node

from r2labels import Registration

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/transforms/"
BEND = "20260608103018-to-20260411134726-r2"
FIBERS = "20260411134726-to-20230205180739-r1"
IMAGE = ("s3://vesuvius-challenge-open-data/PHercParis4/volumes/"
         "20260608103018-1.129um-0.2m-78keV-masked.zarr/0")
LABELS = "https://dl.ash2txt.org/other/dev/meshes/s1a-fibers-230125-ome.zarr/0"
START = (9756, 14433, 11786)  # ZYX, the fourth published holdout center's native crop
SHAPE = (32, 64, 64)


def registration(key, digest):
    with urlopen(BASE + key + "/fit/transform.json", timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"registration changed for {key}")
    return Registration.from_dict(json.loads(data))


def pull():
    to_april = registration(BEND, "e381d6e25bb889cff7e0566fe2d51d8b81106ba204cff30147792fd5d4150672")
    to_fibers = registration(FIBERS, "d9443fc545b5e53cec50b1e65a284679ba18c4293cd3efa354b939d0b2c477c4")
    warp = to_april.then(to_fibers)
    image = open_node(IMAGE, auth=None)
    labels = open_node(LABELS)
    bounds = tuple(slice(s, s + n) for s, n in zip(START, SHAPE))
    ct = np.asarray(image[bounds])
    patch = warp.read(labels, START, SHAPE)
    expected = [
        (ct, "ef373cd02a975e1262bc9242ca9fde67f437243aff54b6565b5af17ebb1cd5d1"),
        (patch.values, "814090d92667d46c6c6d6d0a66bcb542a7a6f82423d924c005537bd0e9973229"),
        (patch.valid, "4017b7a27f5d49ed213ab864b83f7d1f706ecc1039001dadcffed8df6bccddd1"),
    ]
    for a, digest in expected:
        if a.shape != SHAPE or hashlib.sha256(a.tobytes()).hexdigest() != digest:
            raise ValueError("sample differs from the published reference")
    return ct, patch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output file")
    image, patch = pull()
    with args.output.open("xb") as f:
        np.savez_compressed(f, image=image, labels=patch.values, valid=patch.valid, start_zyx=START)
    print(f"{np.count_nonzero(patch.values):,} foreground voxels, "
          f"{patch.valid.sum():,} in bounds, shape {image.shape}")


if __name__ == "__main__":
    main()
