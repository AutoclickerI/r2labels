"""Check paired traces in their original order before computing any summaries."""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import re
import statistics as stats

METHODS = ("volreg", "tangent", "reader")
SIZES = (115, 60, 48)


def read(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def require(test, why):
    if not test:
        raise ValueError(why)


def spread(a):
    q1, _, q3 = stats.quantiles(a, method="inclusive")
    return dict(values=a, median=stats.median(a), q1=q1, q3=q3)


def expected(order):
    for t, n in enumerate(SIZES):
        for method in order:
            if method == "tangent" and t == 2:
                continue
            for phase, size in (("warmup", 2), ("measured", n)):
                for i in range(size):
                    yield method, t, i, phase


def summarize(folder, evidence, memory=False):
    truth = {}
    for t, name in enumerate(("addresses", "fibers")):
        records = read(evidence / f"{name}.jsonl")
        require(len(records) == SIZES[t], f"incomplete {name}")
        for i, r in enumerate(records):
            require(r["i"] == i and r["n"] == 131072, f"wrong crop {name} {i}")
            truth[t, i] = r["address"] if t == 0 else [r["labels"], r["valid_mask"]]
    times, peaks = defaultdict(list), defaultdict(list)
    for k, order in enumerate(itertools.permutations(METHODS)):
        trace = read(folder / f"round-{k}.jsonl")
        sums = defaultdict(int)
        for actual, exp in zip(trace, expected(order), strict=True):
            method, task, i, stage, dt, sig = actual
            require(tuple(actual[:4]) == exp, f"round {k} expected {exp}")
            require(type(dt) is int and dt > 0, f"invalid duration at {exp}")
            if task == 2:
                require(re.fullmatch("[a-f0-9]{64}", sig), f"invalid hash at {exp}")
            require(truth.setdefault((task, i), sig) == sig, f"output changed at {exp}")
            if stage == "measured":
                sums[task, method] += dt
        for key, dt in sums.items():
            times[key].append(dt / 1e6)

    if memory:
        for k in (1, 2, 3):
            records = read(folder / f"memory-{k}.jsonl")
            order = (r for r in sorted(times, key=lambda x: (x[0], METHODS.index(x[1]))))
            for row, key in zip(records, order, strict=True):
                task, method = key
                require(key == (row["task"], row["method"]), f"wrong memory trial {k}")
                require(row["peak_kib"] >= max(row["start_kib"], row["initial_peak_kib"],
                                               row["end_kib"]) > 0, f"inconsistent RSS at {key}")
                want = [truth[task, i] for i in range(SIZES[task])]
                require(row["checks"] == ([s[0] for s in want] if task == 1 else want),
                        f"changed memory workload {key}")
                peaks[key].append(row["peak_kib"])
    rows = []
    for task, method in sorted(times):
        key = task, method
        rec = dict(task=task, method=method, size=SIZES[task], ms=spread(times[key]))
        if method != "reader":
            paired = [a-b for a, b in zip(times[key], times[task, "reader"], strict=True)]
            rec["ms_minus_reader"] = spread(paired)
        if memory:
            rec["peak_kib"] = spread(peaks[key])
        rows.append(rec)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parents[1] / "evidence")
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.traces, args.evidence, args.memory), indent=2))


if __name__ == "__main__":
    main()
