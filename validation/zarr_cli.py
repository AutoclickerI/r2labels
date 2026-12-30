"""Run the installed command and its module entry point on real local Zarr arrays."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import zarr


def write(path, data):
    a = zarr.open_array(str(path), mode="w", shape=data.shape, chunks=(4, 9, 11), dtype=data.dtype)
    a[:] = data


def main():
    if not __debug__:
        raise SystemExit("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        grid = np.indices((19, 27, 89))
        z, y, x = grid
        image = (x + 100 * y + 3000 * z).astype(np.uint16)
        labels = ((x + y * 3 + z * 17) % 257).astype(np.uint16)
        labels[1, 3:22, 17:23] = 65535
        write(root / "image.zarr", image)
        write(root / "labels.zarr", labels)
        # x' = x - 9.5, y' = y+1, z' = z. The nearest x address is x-9.
        m = [[1., 0., 0., -9.5], [0., 1., 0., 1.], [0., 0., 1., 0.]]
        doc = dict(schema_version="1.0.0", fixed_volume="labels", moving_landmarks=[],
                   fixed_landmarks=[], transformation_matrix=m)
        source = root / "transform.json"
        source.write_text(json.dumps(doc))
        shape = (6, 11, 73)
        want = np.full(shape, 1703, np.uint16)
        want[:, :, 6:] = labels[1:13:2, 3:25:2, :67]
        mask = np.ones(shape, bool)
        mask[:, :, :6] = False
        for k, prefix in enumerate((["r2labels"], [sys.executable, "-m", "r2labels"])):
            out = root / f"result-{k}.npz"
            args = prefix + ["transform.json", "labels.zarr", out.name, "--image", "image.zarr",
                             "--start", "1", "2", "3", "--shape", "6", "11", "73",
                             "--step", "2", "2", "1", "--fill", "1703"]
            subprocess.run(args, cwd=root, check=True)
            with np.load(out, allow_pickle=False) as result:
                np.testing.assert_array_equal(result["valid"], mask)
                np.testing.assert_array_equal(result["labels"], want)
                np.testing.assert_array_equal(result["image"], image[1:13:2, 2:24:2, 3:76])
                assert result["transform_sha256"].item() == hashlib.sha256(source.read_bytes()).hexdigest()
                assert result["labels"].dtype == want.dtype and (result["labels"] == 65535).any()
            before = out.read_bytes()
            r = subprocess.run(args, cwd=root, capture_output=True)
            assert r.returncode and b"already exists" in r.stderr and out.read_bytes() == before
        print("Checked console and module on Zarr", zarr.__version__, "NumPy", np.__version__)


if __name__ == "__main__":
    main()
