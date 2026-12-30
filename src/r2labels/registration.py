"""The file format is defined by Villa's volume-registration pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _grid
from .sampling import addresses, read


def _numbers(value, name, shape):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.shape != shape:
        raise ValueError(f"{name} must be numeric with shape {shape}")
    a = raw.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"nonfinite {name}")
    # Immutable backing store. Mutating a caller's array later must never
    # change only one of the slow and fast evaluators.
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(shape)


def _rows(value, name):
    a = np.asarray(value)
    if a.shape == (0,):
        a = np.empty((0, 3))
    if a.ndim != 2:
        raise ValueError(f"expected an array of triples for {name}")
    return _numbers(a, name, (len(a), 3))


@dataclass(frozen=True, eq=False, slots=True)
class _Spline:
    centre: np.ndarray
    scale: float
    control: np.ndarray
    weights: np.ndarray
    affine: np.ndarray

    @classmethod
    def parse(cls, d):
        if not isinstance(d, dict):
            raise ValueError("expected a spline object")
        if d.get("kernel", "-r") != "-r":
            raise ValueError("only the 3-D -r kernel is supported")
        if d.get("model", "thin-plate-spline") != "thin-plate-spline":
            raise ValueError("unsupported spline model")
        centre = _numbers(d["centre"], "centre", (3,))
        scale = float(_numbers(d["scale"], "scale", ()))
        if scale <= 0:
            raise ValueError("spline scale must be positive")
        points = _rows(d["control_points"], "control_points")
        with np.errstate(over="raise", invalid="raise"):
            controls = _numbers((points - centre) / scale, "normalized controls", points.shape)
        controls = _numbers(controls.T, "coordinate columns", controls.T.shape).T
        weights = _numbers(d["weights"], "weights", points.shape)
        return cls(centre, scale, controls, weights, _numbers(d["affine"], "affine", (4, 3)))


def _apply(matrix, points):
    return points @ matrix[:, :3].T + matrix[:, 3]


def _coefficients(matrix, spline, post):
    """Combine only for candidate generation, keeping absolute condition scales."""
    scale, centre = 1.0, np.zeros(3)
    extra = np.zeros((4, 3))
    controls = weights = np.empty((0, 3))
    if spline is not None:
        scale, centre = spline.scale, spline.centre
        controls, weights, extra = spline.control, spline.weights, spline.affine

    with np.errstate(over="ignore", invalid="ignore"):
        # For |x_j| <= X_j, bound the size of the expanded absolute sums by
        # S @ [X, 1]. Include normalization and both frames before cancellation.
        norm_weight = np.abs(weights).sum(axis=0)
        local = np.abs(extra[1:]).T + norm_weight[:, None]
        terms = np.abs(matrix)
        terms[:, :3] += local / scale
        terms[:, 3] += np.abs(extra[0]) + local @ (np.abs(centre) / scale)
        terms[:, 3] += np.abs(weights).T @ np.abs(controls).sum(axis=1)
        if post is not None:
            rot = post[:, :3]
            matrix = rot @ matrix
            matrix[:, 3] += post[:, 3]
            terms = np.abs(rot) @ terms
            terms[:, 3] += np.abs(post[:, 3])
            extra = extra @ rot.T
            weights = weights @ rot.T
        packed = np.concatenate(([scale], centre, matrix.ravel(), extra.ravel(),
                                 terms.ravel(), np.column_stack((controls, weights)).ravel()))
    if not np.isfinite(packed).all():
        # Large intermediate bounds invalidate the shortcut even when the
        # point map itself can still return a well-defined value.
        return None
    return packed.tobytes()


class Registration:
    """A map from moving image XYZ to fixed label XYZ, in native voxel units.

    Use :meth:`load` for a local transform.json. Declare any second, affine
    change of label frame with :meth:`then`. Only the final sample is rounded.
    """

    __slots__ = ("_matrix", "_spline", "_reverse", "_post", "_packed", "_fixed")

    def __init__(self, matrix, *, fixed_volume="", _spline=None, _reverse=None, _post=None):
        self._matrix = _numbers(matrix, "transformation_matrix", (3, 4))
        self._spline = _spline
        self._reverse = _reverse
        self._post = _post
        self._fixed = fixed_volume
        self._packed = _coefficients(self._matrix, _spline, _post)

    @property
    def fixed_volume(self):
        """Destination identifier from the label-side transform, if supplied."""
        return self._fixed

    @property
    def deformed(self):
        return self._spline is not None

    @classmethod
    def load(cls, path):
        """Read a local Villa transform.json. Fetching remote files is up to the caller."""
        return cls.from_dict(json.loads(Path(path).read_bytes()))

    @classmethod
    def from_dict(cls, document):
        """Parse the fields used to evaluate a 1.0.0 through 1.3.0 map."""
        if not isinstance(document, dict):
            raise ValueError("expected a transform.json object")
        version = document.get("schema_version")
        if version not in ("1.0.0", "1.1.0", "1.2.0", "1.3.0"):
            raise ValueError(f"unsupported schema_version {version!r}")
        try:
            fixed = document["fixed_volume"]
            if not isinstance(fixed, str):
                raise ValueError("fixed_volume must be a string")
            for key in ("moving_landmarks", "fixed_landmarks"):
                _rows(document[key], key)
            forward = reverse = None
            if "deformation" in document:
                deformation = document["deformation"]
                if not isinstance(deformation, dict) or deformation.get("model") != "thin-plate-spline":
                    raise ValueError("unsupported deformation model")
                forward = _Spline.parse(deformation)
                if "inverse" in deformation:
                    reverse = _Spline.parse(deformation["inverse"])
            return cls(document["transformation_matrix"], fixed_volume=fixed,
                       _spline=forward, _reverse=reverse)
        except KeyError as exc:
            raise ValueError(f"missing transform field {exc.args[0]}") from exc
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("unrepresentable transform coefficients") from exc

    def inverse(self):
        """Use the separately fitted inverse. It need not be a mathematical inverse."""
        if self._post is not None:
            raise ValueError("invert the two original transforms in reverse order")
        if self.deformed and self._reverse is None:
            raise ValueError("deformed registration has no stored inverse")
        linear = np.linalg.inv(self._matrix[:, :3])
        matrix = np.column_stack((linear, -linear @ self._matrix[:, 3]))
        return Registration(matrix, _spline=self._reverse, _reverse=self._spline)

    def then(self, affine):
        """Apply one additional affine to continuous coordinates in the fixed frame."""
        if not isinstance(affine, Registration) or affine.deformed or affine._post is not None:
            raise ValueError("the second map must be a single affine registration")
        if self._post is not None:
            raise ValueError("only one additional affine is supported")
        return Registration(self._matrix, fixed_volume=affine.fixed_volume,
                            _spline=self._spline, _post=affine._matrix)

    def points_xyz(self, xyz):
        """Return continuous float64 XYZ for any shape (..., 3), without clipping."""
        x = np.asarray(xyz, dtype=np.float64)
        if x.ndim < 1 or x.shape[-1] != 3 or not np.isfinite(x).all():
            raise ValueError("finite XYZ triples required")
        x = np.ascontiguousarray(x)
        p = x.reshape(-1, 3)
        s = self._spline
        out = np.empty_like(p)
        batch = 65536
        if s is not None:
            # Limit the distance matrix to 16 MiB, or one row for huge files.
            batch = min(batch, max(1, (2 << 20) // max(1, len(s.control))))
            scratch = np.empty((min(len(p), batch), len(s.control)), dtype=np.float64)
        with np.errstate(over="raise", invalid="raise"):
            for start in range(0, len(p), batch):
                chunk = p[start:start + batch]
                y = _apply(self._matrix, chunk)
                if s is not None:
                    u = (chunk - s.centre) / s.scale
                    design = np.column_stack((np.ones(len(chunk)), u))
                    distances = scratch[:len(u)]
                    _grid.radial(np.ascontiguousarray(u), s.control.T, distances)
                    y += distances @ s.weights + design @ s.affine
                if self._post is not None:
                    y = _apply(self._post, y)
                out[start:start + len(chunk)] = y
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite mapped coordinate")
        return out.reshape(x.shape)

    def addresses(self, start_zyx, shape_zyx, *, step_zyx=(1, 1, 1)):
        """Return int64 nearest indices in a (*shape_zyx, 3) ZYX array, unclipped."""
        return addresses(self, start_zyx, shape_zyx, step_zyx)

    def read(self, labels, start_zyx, shape_zyx, *, step_zyx=(1, 1, 1), fill=0):
        """Read a categorical patch and an in-bounds mask. All volume axes are ZYX."""
        return read(self, labels, start_zyx, shape_zyx, step_zyx, fill)
