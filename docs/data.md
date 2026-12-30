# Data, attribution and reuse

The [MIT license](../LICENSE) covers the software. The source scans,
annotations and the resulting images here retain their own terms.
Follow the [Vesuvius Challenge data and citation policy](https://scrollprize.org/data#licenses).
The default data license is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
unless the provider specifies otherwise. The figures and accompanying
data-derived examples in this repository are available on those same
noncommercial terms. No whole volumes or model weights are included.

## Source material

- **PHerc0841** uses the [published moving-to-fixed fit](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json)
  from March 2026 into August 2025. The alignment panels use the fixed
  CT at level 0 and the moving CT at level 2. The 115 address tests use
  the 48 centers from [the original report](https://github.com/ScrollPrize/villa/issues/3213)
  and all 67 centers in the [released holdout](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/holdout.json).
- **PHercParis4** uses the [June-to-April deformation](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/transforms/20260608103018-to-20260411134726-r2/fit/transform.json)
  followed by the [April-to-2023 affine](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/transforms/20260411134726-to-20230205180739-r1/fit/transform.json).
  It pairs June CT with [the public S1A fiber array](https://dl.ash2txt.org/other/dev/meshes/s1a-fibers-230125-ome.zarr/).
  The 60 locations are all the April-frame centers in the
  [June-to-April holdout](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/transforms/20260608103018-to-20260411134726-r2/holdout.json).
- For both released lists, the coordinate file reverses the three
  components of each `centre_zyx`. It leaves the order of the patches
  intact. These coordinates are public evaluation inputs. No human
  assessment of a patch was used to choose or exclude a case.

[Array paths, crop and chunk hashes](../validation/sources.json) ·
[Coordinates](../validation/centres_xyz.json) ·
[Published registrations](../validation/maps.sha256)

The images are adaptations. The fiber panels crop the native CT, display
the sampled labels and highlight changes. The alignment panels resample
the moving CT into the fixed grid. Grayscale display scaling, annotations
and comparisons were added here. See [figure generation](../validation/figures.py).

## Credit

For the recent CT volumes, cite **G. Angelotti, S. Parsons, S. Johnson,
E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson,
H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and
W. B. Seales**, [*Vesuvius Challenge – CT Scans of Herculaneum Papyri*](https://scrollprize.org/data#how-to-cite),
Vesuvius Challenge.

Data used for the legacy Scroll 1 reference frame originate from
**EduceLab-Scrolls**, copyright EduceLab/The University of Kentucky.
See **S. Parsons, C. S. Parker, C. Chapman, M. Hayashida and W. B. Seales**
(2023), [*EduceLab-Scrolls*](https://doi.org/10.48550/arXiv.2304.02084).
Retain the dataset credit and follow the additional citation requirements
for publications using those data.

Thanks to the [Villa authors](https://github.com/ScrollPrize/villa/tree/521da2e0150349d3cbff46c549b5cec9ed479a37)
for the registration pipeline and reader, to
[vivogf](https://github.com/ScrollPrize/villa/issues/3213) for the
reproduction case and first-order comparison, and to
[milkem223](https://github.com/ScrollPrize/villa/issues/3213#issuecomment-8188664951)
for explaining the sampling direction. The C++ comparison in
`validation/reference` independently implements the first-order method
described in the issue. Validation imports the
[original Villa software](https://github.com/ScrollPrize/villa/blob/521da2e0150349d3cbff46c549b5cec9ed479a37/LICENSE)
from a separate checkout.
