# r2labels

Sample categorical labels through a Vesuvius registration while keeping
the CT on its native grid. Give the reader a moving-image crop and a
fixed label array. It evaluates the published spline, rounds once, and
returns the label values and an in-bounds mask.

[Villa issue #3213](https://github.com/ScrollPrize/villa/issues/3213)
describes a concrete failure. The cross-frame loader at
[`521da2e`](https://github.com/ScrollPrize/villa/blob/521da2e0150349d3cbff46c549b5cec9ed479a37/vesuvius/src/vesuvius/data/affine.py#L51-L69)
rejects schema 1.3.0. Ignoring the bend changes which voxels supply the
labels. On **PHercParis4**, dropping the deformation changed **16,571**
fiber values. Rounding at the intermediate scan changed **11,945**.
All 60 crops took **83.43 ms** with decoded label data in memory, versus
**194.10 ms** with a native implementation of the first-order method
from the issue. [Timing and limits](#runtime)

![Native CT, affine-only labels, deformed labels and differences for the largest, median and smallest changes among crops with foreground.](docs/fibers.png)

[All 11 crops with foreground](docs/fibers-all.png) ·
[All 60 cases, including the two outside the label volume](evidence/fibers.jsonl) ·
[Data credits and licensing](docs/data.md)

## Get a crop

Build from this checkout with Python 3.10 or later, Python development
headers and a C++20 compiler. The runtime depends on NumPy. The
validation tools have [additional dependencies](validation/README.md).

```sh
python -m pip install .
```

The actual [Villa label read](https://github.com/ScrollPrize/villa/blob/521da2e0150349d3cbff46c549b5cec9ed479a37/vesuvius/src/vesuvius/models/datasets/cross_frame_dataset.py#L671-L688)
starts in image space. Use the **forward** transform if the image is
moving and the labels are fixed. Arrays, crop starts, shapes, strides
and returned indices are in **ZYX** order. Continuous point coordinates
and the matrices in the file are **XYZ**.

```python
import numpy as np
from r2labels import Registration

# Image 20260319124803, labels on 20250821151531, both at level zero.
warp = Registration.load("transform.json")
labels = np.load("fixed_labels.npy", mmap_mode="r")
patch = warp.read(labels, start_zyx=(2520, 20945, 8707), shape_zyx=(32, 64, 64))
values, valid = patch.values, patch.valid
```

The label array can be a memory map, a Zarr array, or a Villa
`vc_reader` reader. Any 3-D source with `shape`, `dtype` and basic slices
works. The reader preserves integer and Boolean label values. A stored
zero, an unknown-class sentinel and out-of-bounds space are distinct.
The mask marks geometry only. It cannot tell whether a chunk exists,
whether a voxel was annotated, or whether two scans are well aligned.

To write a paired crop from local arrays, run

```sh
r2labels transform.json fixed_labels.npy crop.npz --image moving.npy \
    --start 2520 20945 8707 --shape 32 64 64
```

The archive contains `image` if supplied, `labels`, `valid`, the start and
step, the mapping direction, and the SHA-256 of each transform. The
command refuses to overwrite an existing file. Use
`python -m pip install '.[zarr]'` to pass Zarr **array** paths to the
command, for example `labels.zarr/0`.

## Try real data

With [Villa's CPU reader](https://github.com/ScrollPrize/villa/tree/521da2e0150349d3cbff46c549b5cec9ed479a37/vc_reader)
installed, run [the public example](examples/paris.py). It fetches two
small registrations and only the chunks needed for one PHercParis4
patch. It checks the actual image, label and mask bytes before writing.

```sh
python examples/paris.py paris.npz
```

The example returns 18,772 foreground voxels among 131,072 valid samples.
This is case 03 above. For a batched example in the Villa PyTorch
environment, run `python examples/paired_dataset.py`. Its
[`PairedCrops`](examples/paired_dataset.py) opens the volumes inside each
worker process. Choose your own patch starts and training split.

The PHercParis4 example crosses two registrations. The first applies
the deformation from `20260608103018` into `20260411134726`. The second
maps continuous positions into the `20230205180739` fiber frame.

```python
first = Registration.load("to_april.json")
second = Registration.load("to_fibers.json")
warp = first.then(second)
patch = warp.read(labels, (9756, 14433, 11786), (32, 64, 64))
```

Use `--then to_fibers.json` for the same composition in the command.
The second map must be affine. No intermediate volume is resampled.

### Find foreground before reading CT

Use [the foreground example](examples/foreground.py) to find crop starts
for `PairedCrops`. It checks what the sampler returns on the image
grid, including the validity mask. Run this snippet with the `examples`
directory on the import path. Set `labels` to the S1A array and `warp`
to the two-map registration above.

```python
from foreground import cover, find

shape = (32, 64, 64)
starts = cover((9756, 14433, 11786), (9820, 14561, 11914), shape)
for hit in find(warp, labels, starts, shape, lambda x: x > 0):
    print(hit.start_zyx, hit.selected_count, hit.low_zyx, hit.high_zyx)
```

Bounds are absolute, half-open ZYX intervals in the native image.
Replace the predicate with the exact classes used by your task.
The example scans each proposed grid. It keeps no position cache.
The last grid on an axis may overlap the preceding one. Choose disjoint
regions **before** assigning training and evaluation splits. The
[60-crop check](evidence/foreground.jsonl) lists all eleven matches.

## Inspect the mapping

- `warp.points_xyz(points)` returns continuous float64 coordinates.
- `warp.addresses(start_zyx, shape_zyx)` returns an unclipped int64
  array of shape `(Z, Y, X, 3)` with ZYX at each voxel.
- `warp.inverse()` or `--inverse` uses the stored reverse spline for a
  single deformed map. If the file has no reverse fit, this raises.
  To invert two maps, apply their inverses in reverse order to points.
- `step_zyx` is a positive integer stride in the native frame. The caller
  supplies level-zero voxel centers. Decimated grid origins can have
  fractional offsets. See [coordinate conventions](docs/method.md).

The reader supports Villa schema versions 1.0.0 through 1.3.0, 3 × 4
affines and the 3-D thin-plate spline with kernel −r. It uses no
scroll-specific calibration or learned model.

## What the comparisons show

| Public cases | What was checked | Result |
| --- | --- | --- |
| [PHerc0841](evidence/addresses.jsonl) · 115 crops | Nearest addresses against the original dense forward spline | 0 differences in 15,073,280 |
| [PHercParis4](evidence/fibers.jsonl) · 60 crops | Composed addresses, fiber values and validity | 0 differences in 7,864,320 samples |
| [PHerc0841](evidence/alignment.jsonl) · 48 CT blocks | Gradient correlation using the stored inverse and the affine inverse | Improved in 41, worse in 7. Median paired change +0.057 |

The second row includes 7,602,176 in-bounds voxels. Eleven crops had
foreground. Omitted deformation and early rounding were compared only
where both maps returned in-bounds addresses.

![Fixed CT and two moving resamplings for three ordered examples, with the measured changes for all 48 blocks.](docs/alignment.png)

The first two tests measure agreement with the published maps. The
third checks the effect of those maps on CT alignment. None establishes
correct papyrus-layer identity or better model accuracy.

A separate [catalog test](evidence/catalog.jsonl) generated new positions
after freezing the reader. All 217,301 addresses, labels and validity
flags agreed with the direct calculation across 46 files, 45 distinct
by content, in both directions.

## Runtime

Each cell gives milliseconds for the **whole row**, median [Q1, Q3]
across six orders on one CPU core. The direct reference uses Villa's
full double-precision spline. The C++ tangent control uses the
[first-order bound in #3213](https://github.com/ScrollPrize/villa/issues/3213)
and recomputes uncertain addresses. The continuous inverse requires
actual coordinates, so that discrete control does not apply.

| Warm CPU workload | Full spline | Tangent with retry | r2labels |
| --- | ---: | ---: | ---: |
| 115 address grids | 23,342.96 [23,309.40, 23,344.51] | 281.76 [281.51, 281.98] | **71.05 [70.96, 71.20]** |
| 60 label crops with masks | 6,982.78 [6,981.92, 6,983.86] | 194.10 [193.60, 194.37] | **83.43 [83.29, 83.51]** |
| 48 continuous inverse grids | 2,716.90 [2,714.07, 2,720.12] | — | **1,794.13 [1,793.03, 1,796.70]** |

These are in-memory operations. Loading registrations, decoding chunks,
network latency, CT interpolation and training are outside the clock.
The continuous inverse used **4,588 KiB more** peak process memory than
the full reference. See the [raw trials](evidence/traces/) and
[time and memory protocol](validation/README.md#paired-time-and-peak-memory).

[Method and limits](docs/method.md) · [Reproduction](validation/README.md) ·
[Data and attribution](docs/data.md)

## License and authorship

AutoclickerI developed and tested this project with AI assistance.
The [MIT license](LICENSE) covers the software. The CT-derived figures
and referenced data have [separate terms](docs/data.md).
