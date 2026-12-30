"""Read only the slices used in the published comparison. No whole-volume downloads."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).parent
ASSETS = json.loads((HERE / "sources.json").read_bytes())
POINTS = json.loads((HERE / "centres_xyz.json").read_bytes())
ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SHAPE = (32, 64, 64)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def get(cache, url, expected):
    if not cache.is_file():
        print("Fetching", url, flush=True)
        with urlopen(url, timeout=90) as response:
            blob = response.read()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"source changed at {url}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(blob)
    blob = cache.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"unexpected cache contents at {cache}")
    return blob


def registration_files(cache):
    by_key = {key.split("/")[2]: (h, key) for h, key in
              (row.split() for row in (HERE / "maps.sha256").read_text().splitlines())}
    for key in ("20260319124803-to-20250821151531-r2",
                "20260608103018-to-20260411134726-r2",
                "20260411134726-to-20230205180739-r1"):
        checksum, path = by_key[key]
        target = cache / "maps" / checksum
        get(target, ROOT + path, checksum)
        yield target


class Chunks:
    """Minimal *fixture* for three fixed uint8 arrays with pinned v2 chunks."""

    dtype = np.dtype("uint8")

    def __init__(self, cache, key):
        spec = ASSETS[key]
        self.where = cache / key
        self.url = spec["url"]
        self.hashes = spec["chunk_hashes"]
        self.shape = tuple(spec["shape"])
        self.compressed = key == "labels"
        self.seen = set()

    def _chunk(self, cell):
        key = "/".join(map(str, cell))
        blob = get(self.where / key, self.url + "/" + key, self.hashes[key])
        self.seen.add(key)
        if self.compressed:
            from numcodecs import blosc

            blob = blosc.decompress(blob)
        return np.frombuffer(blob, dtype=np.uint8).reshape((128,) * 3)

    def __getitem__(self, slices):
        lo = np.array([s.start for s in slices])
        hi = np.array([s.stop for s in slices])
        if (lo < 0).any() or (hi > self.shape).any() or (hi <= lo).any():
            raise IndexError(slices)
        result = np.empty(hi - lo, dtype=self.dtype)
        for cell in itertools.product(*(range(a // 128, (b + 127) // 128) for a, b in zip(lo, hi))):
            offset = 128 * np.array(cell)
            first = np.maximum(lo, offset)
            last = np.minimum(hi, offset + 128)

            def region(origin):
                return tuple(slice(a, b) for a, b in zip(first - origin, last - origin))

            result[region(lo)] = self._chunk(cell)[region(offset)]
        return result


class NativeCT:
    """The same upstream reader as examples/paris.py. Check the actual voxel bytes."""

    def __init__(self, cache):
        self.where = cache / "paris-ct"
        self.where.mkdir(parents=True, exist_ok=True)
        self.reader = None

    def crop(self, i, start):
        filename = self.where / f"{i}.npy"
        if filename.exists():
            a = np.load(filename, allow_pickle=False)
        else:
            if self.reader is None:
                from vc_reader.reader import open_node

                self.reader = open_node(ASSETS["paris-ct"]["url"], auth=None)
            a = np.asarray(self.reader[tuple(slice(p, p + d) for p, d in zip(start, SHAPE))])
        if a.shape != SHAPE or a.dtype != np.uint8 or digest(a) != ASSETS["paris-ct"]["crops"][i]:
            raise ValueError(f"CT crop {i} changed")
        if not filename.exists():
            np.save(filename, a, allow_pickle=False)
        return a
