# Reproduce the measurements

Run from the repository root. Python 3.10 or newer, a C++20 toolchain
and Python development headers are needed for the extension. For a quick
offline review, the trace checker only uses the standard library.

```sh
python validation/summarize.py evidence/traces --memory
```

It checks trial order, warmups, crop identity, positive durations, paired
output hashes and memory workloads before computing the
[reported numbers](../evidence/summary.json). Timings from incomplete
trials never enter the summary.

## Install and test

```sh
python -m venv /tmp/r2labels-venv
. /tmp/r2labels-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[test,zarr]' jsonschema numcodecs matplotlib
python -m pytest -q
python validation/zarr_cli.py
```

The CLI check creates local Zarr arrays and verifies the console entry
point, `python -m r2labels`, striding, padding, label 65535 and protection
against overwriting an existing file. The core tests also cover reversed
axes, non-contiguous slabs, singleton dimensions, exact and neighboring
half ties, sparse reads, multiple tiles, clipping and out-of-range results.
The installed package passed all 52 tests on Linux with Python 3.10.12,
3.12.16 and 3.14.11. The standalone Zarr check passed with NumPy 1.24.4
and Zarr 2.16.1, and with NumPy 2.3.5 and Zarr 3.1.1.

For the reference pipeline, use the same
[Villa revision](https://github.com/ScrollPrize/villa/commit/521da2e0150349d3cbff46c549b5cec9ed479a37).
A sparse checkout avoids downloading unrelated data. Use a fresh directory.

```sh
VILLA="$(mktemp -d)/villa"
git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa.git "$VILLA"
git -C "$VILLA" sparse-checkout set foundation/volume-registration/pipeline vc_reader
git -C "$VILLA" checkout --detach 521da2e0150349d3cbff46c549b5cec9ed479a37
export PYTHONPATH="$VILLA/foundation/volume-registration/pipeline"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN="$(mktemp -d)"
CACHE="$RUN/cache"
```

The CT example also uses Villa's native `vc_reader`. Its
[build](https://github.com/ScrollPrize/villa/blob/521da2e0150349d3cbff46c549b5cec9ed479a37/vc_reader/CMakeLists.txt)
has its own compiler and system-library requirements. Use the Villa
environment or install those dependencies first. We used its CPU build
with GCC 16.2, CMake 4.5.1, Ninja, nanobind, nlohmann-json, Boost, curl,
zlib, SQLite, Blosc, Blosc2, Zstandard and LZ4. The PyTorch example
requires PyTorch separately. Neither native Villa nor PyTorch is needed
by the package or the following catalog check.

## All published maps in the snapshot

```sh
python validation/check_maps.py "$CACHE/maps" "$RUN/catalog.jsonl" \
    --seed "$(cat evidence/seed.txt)"
```

The [map inventory](maps.sha256) pins 46 records across 13 scroll IDs. Two
affines have the same bytes, so there are 45 distinct files. Both entries
are retained. The test seed was drawn after freezing the candidate.
The public files were known. The coordinates and label lookups in this
test were new. Use a different integer seed for additional trials.

For each map, the test checks forward and reverse directions. It chooses
a grid near a landmark or control, a strided grid with an added affine,
and a singleton grid with signed coordinates. It generates an independent
integer label field, compares the point results with Villa and checks
all three components of every address, the label and the validity mask.
The [recorded run](../evidence/catalog.jsonl) covered 276 grids, 217,301
addresses and 101,590 valid samples. Maximum absolute coordinate error was
zero on that build. Results on other floating-point libraries can differ
in the last bits. No crop is removed if it falls outside the array.

## Real CT and annotations

Read the [data terms and credits](../docs/data.md) first. The scripts
use the public S3 and annotation endpoints. The first replay downloads
307 raw CT chunks from PHerc0841, 74 compressed label chunks, three maps
and the chunks needed for 60 small PHercParis4 CT crops. Keep the cache
for another run. A network or checksum failure stops the comparison.

```sh
python -m pip install -Ccmake.define.VC_READER_ENABLE_CUDA=OFF "$VILLA/vc_reader"
python validation/replay.py "$CACHE" "$RUN/replay"
python validation/foreground_cases.py "$CACHE" "$RUN/foreground.jsonl"
python validation/precision.py "$CACHE" "$RUN/precision.jsonl"
python validation/figures.py "$RUN/replay" "$RUN/figures"
```

- **Addresses.** Map each of 115 fixed centers through the stored inverse
  on PHerc0841. Round the center and subtract (32, 32, 16) in XYZ. Apply
  the forward correction to every native voxel of the resulting patch.
  Compare nearest addresses, including those outside the label domain.
  The affine alone changed 12,509,870 of 15,073,280 addresses.
- **Labels.** Use all 60 PHercParis4 centers and the two maps described
  in [the data notes](../docs/data.md). The independent check evaluates
  the full spline, applies the second affine and gathers from the label
  array with NumPy. Each comparison of label values uses the intersection
  of the two in-bounds masks. Every returned mask is checked separately.
  Two crops have no valid labels. Both stay in the results. The
  [foreground example](../examples/foreground.py) recovered all 11
  positive crops and 129,086 positive samples. Its separate 27-crop
  test checks boxes and selected zeros against explicit enumeration.
- **Alignment.** Reproduce [the reported CT experiment](https://github.com/ScrollPrize/villa/issues/3213)
  at all 48 sites. Use 16 × 48 × 48 fixed-grid blocks, level-2 moving CT,
  trilinear interpolation, Gaussian smoothing with σ = 0.9 samples and
  Pearson correlation of gradient magnitudes. The shared scoring support
  is positive and finite in all three images and eroded twice. These
  regions are from the fitted scan pair. They do not establish anatomical
  truth or out-of-sample training accuracy.
- **Continuous values.** The precision check compares every inverse
  coordinate on those 48 CT blocks with the unmodified Villa pipeline
  and tests the native distance table against SciPy on five additional
  shapes. It tracks bit changes, including signed zero, separately from
  distances in units of least precision. The [recorded check](../evidence/precision.jsonl)
  found zero changed bits in 5,308,416 coordinates and 2,389,810 distances.
  It also checks that a one-unit perturbation is detectable.

For the figures we show the two extremes and median among all 11
foreground crops ranked by changed label count. The full sheet is in
input order. The alignment figure shows the full distribution, including
the seven losses. Scripts write new output files so that a previous
result cannot silently become part of a new run.

## Paired time and peak memory

The reference is the unmodified
[Villa correction](https://github.com/ScrollPrize/villa/blob/521da2e0150349d3cbff46c549b5cec9ed479a37/foundation/volume-registration/pipeline/volreg/cores/deformable.py)
in blocks of 4,096 points. The second control implements the
[first-order tangent and direct retry](https://github.com/ScrollPrize/villa/issues/3213)
in native C++ for discrete addresses. That approach does not produce
exact continuous coordinates. Its code is only in `validation/reference`.
For label reads the controls use the same native bounds and gather as
the reader. All three get the same decoded label regions in memory.

Use a quiet CPU core with its sibling idle. Set the thread counts as
above before starting Python. A run first verifies the local fixtures.
It excludes file retrieval, decompression, registration loading, unrelated
image I/O and output hashing from the clock. Each process warms each
method on two cases, then times every case once. The six processes use
all permutations of method order. Each timing is the sum of the raw
per-case nanoseconds for the indicated task in one process.

```sh
c++ -shared -fPIC -std=c++20 -Wall -Wextra -Werror -O3 -ffp-contract=off \
    -fno-math-errno -fno-trapping-math validation/reference/tangent.cpp -o "$RUN/ref.so"
mkdir "$RUN/traces"
for k in 0 1 2 3 4 5
do
    python validation/benchmark.py "$CACHE" "$RUN/ref.so" "$RUN/traces/round-$k.jsonl" --round "$k"
done
python validation/summarize.py "$RUN/traces"

# Optional Linux memory study, separate from the clock.
for k in 1 2 3
do
    python validation/memory.py "$CACHE" "$RUN/ref.so" "$RUN/traces/memory-$k.jsonl"
done
python validation/summarize.py "$RUN/traces" --memory
```

Each row of a [time trace](../evidence/traces/round-0.jsonl) holds
`[method, task, index, phase, elapsed_ns, output_digest]`. Tasks 0, 1 and
2 are respectively discrete addresses, label reads and continuous points.
A label digest includes both the value hash and mask hash. Two interrupted
time attempts were discarded and repeated in the original order. A memory
attempt interrupted before launch was repeated too. The summaries use
the median and inclusive first and third quartiles.

We observed an Intel Core i7-7700K on x86-64 Linux with CPython 3.14.4,
NumPy 2.3.5, SciPy 1.16.3 and numcodecs 0.16.6. GCC 15.2 compiled the
tangent control. The reader wheel was built using GCC 16.2 and CPython
3.14.11. The native module used for all timed runs, catalog checks and
precision measurements had SHA-256
`874195cf9b1c369c47a456a52e57ac7b180e6b618d370c8a6394dbc08bf33149`.
The native tangent control had SHA-256
`1f4208c0aa7b3f68efac3d3f402a9563aea17578da0ea3097e6696735ff060e8`.
These hashes identify local builds. Recompiling elsewhere may change them.

Linux memory results are the median of three child-process high-water
marks in KiB from `/proc/self/status`. Children inherited the same
inputs, imports and preloaded controls. These are absolute resident
sizes with an initial footprint of about 61,300 KiB. They include the
Python runtime and shared pages.

| Task | Full spline | Tangent with retry | r2labels |
| --- | ---: | ---: | ---: |
| Address grids | 93,492 | 75,784 | 75,172 |
| Label crops | 92,444 | 72,220 | 69,204 |
| Continuous inverse | 78,600 | — | 83,188 |

The continuous operation uses **4,588 KiB more** than the full reference
in this comparison. See [buffer limits](../docs/method.md). Device-wide
throughput ceilings for these mixed operations are unverified.

## Scope of upstream tests

During validation at the pinned Villa revision, the registration pipeline
suite passed 122 of 124 tests. Two tests imported a missing
`research.nonrigid.bend` helper. They exercise a planted deformation
and the stored inverse. We kept those failures separate from the
package tests. The upstream real-data loader fixture passed two of three
tests. Its small-region foreground test constructed a dataset without
`_scan_level`. A separate diagnostic with the missing attributes
`_scan_level` and `valid_label_values` initialized to `None` found 3,381
patches. The original test remains a failure. In the selected native
reader CPU tests, 63 tests passed and six CUDA-dependent tests skipped.
No GPU performance or full upstream compatibility is claimed.
