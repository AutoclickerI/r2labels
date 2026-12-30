"""Linux process peak resident size for the same resident workloads as benchmark.py."""

from __future__ import annotations

import argparse
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from numcodecs import blosc

from benchmark import POINTS, SHAPE, apply, digest, get_cases, sampling


def memory():
    rows = (line.split() for line in Path("/proc/self/status").read_text().splitlines())
    stats = {r[0]: int(r[1]) for r in rows if r[0] in ("VmRSS:", "VmHWM:") and r[2] == "kB"}
    return stats["VmRSS:"], stats["VmHWM:"]


def samples(inputs, task, method, grid, inverse):
    readers, controls, cases, sources, direct = inputs
    for i in range((115, 60, 48)[task]):
        if task == 2:
            points = grid + POINTS["issue"][i]
            x = inverse.points_xyz(points) if method == "reader" else apply(direct, points)
            yield digest(x)
            continue
        r = cases[task][i]
        start = np.asarray(r["start_xyz"], dtype=np.float64)
        pos = tuple(r["start_xyz"][::-1])
        if task == 0:
            if method == "reader":
                x = readers[0].addresses(pos, SHAPE).reshape(-1, 3)[:, ::-1]
            else:
                x = controls[0].addresses(start, method)
            assert digest(x) == r["address"]
            yield r["address"]
        else:
            source = sources[i]
            if method == "reader":
                patch = readers[1].read(source, pos, SHAPE)
                values, valid = patch.values, patch.valid
            else:
                a = controls[1].addresses(start, method)
                values, valid = sampling._gather(source, source.shape,
                                                np.ascontiguousarray(a[:, ::-1]), source.dtype, 0)
            assert (digest(values), digest(valid)) == (r["labels"], r["valid_mask"])
            yield r["labels"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if not __debug__ or not sys.platform.startswith("linux"):
        p.error("use Linux with assertions enabled")
    blosc.set_nthreads(1)
    inputs = get_cases(args.cache, ct.CDLL(str(args.reference.resolve())))
    grid = np.indices((16, 48, 48), dtype=float)[::-1].reshape(3, -1).T.copy() - [24, 24, 8]
    inverse = inputs[0][0].inverse()
    gc.collect()
    # Keep all inputs equally resident. Each job gets its own high-water mark.
    with args.output.open("x") as f:
        for task in range(3):
            for method in ("volreg", "tangent", "reader"):
                if task == 2 and method == "tangent":
                    continue
                if len(list(Path("/proc/self/task").iterdir())) != 1:
                    p.error("use a single-threaded interpreter and BLAS")
                pid = os.fork()
                if not pid:
                    try:
                        baseline, initial_peak = memory()
                        checks = list(samples(inputs, task, method, grid, inverse))
                        end, peak = memory()
                        print(json.dumps(dict(method=method, task=task, start_kib=baseline,
                                              initial_peak_kib=initial_peak, end_kib=end,
                                              peak_kib=peak, checks=checks)), file=f, flush=True)
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                    os._exit(0)
                if os.waitpid(pid, 0)[1]:
                    raise RuntimeError(f"incomplete {task} {method}")
    groups = {}
    for line in args.output.read_text().splitlines():
        r = json.loads(line)
        assert groups.setdefault(r["task"], r["checks"]) == r["checks"]
        print(r["method"], r["task"], r["start_kib"], r["peak_kib"], "KiB", flush=True)


if __name__ == "__main__":
    main()
