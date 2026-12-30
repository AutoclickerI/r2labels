"""Counterexamples to unsafe local linearization or early integer conversion."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from r2labels import Registration


def model(knots, weights, scale=1.0, shift=(0., 0., 0.)):
    m = np.column_stack((np.eye(3), shift))
    d = dict(model="thin-plate-spline", centre=(0, 0, 0), scale=scale,
             control_points=knots, weights=weights, affine=np.zeros((4, 3)))
    return dict(schema_version="1.2.0", fixed_volume="out", fixed_landmarks=[],
                moving_landmarks=[], transformation_matrix=m, deformation=d)


def oracle(doc, start, shape, step):
    x = np.indices(shape).reshape(3, -1).T * step + start
    x = np.ascontiguousarray(x[:, ::-1], dtype=np.float64)
    d, m = doc["deformation"], doc["transformation_matrix"]
    u = x / d["scale"]
    c = np.asarray(d["control_points"]) / d["scale"]
    y = x @ m[:, :3].T + m[:, 3] + (-cdist(u, c) @ d["weights"])
    lo = np.floor(y)
    return (lo + (y - lo >= .5)).astype(np.int64)[:, ::-1].reshape(shape + (3,))


def check(doc, shape, start=(0, 0, 0), step=(1, 1, 1)):
    expected = oracle(doc, start, shape, step)
    got = Registration.from_dict(doc).addresses(start, shape, step_zyx=step)
    np.testing.assert_array_equal(got, expected)


def test_near_cusp_and_distant_terms_share_a_tile():
    knots = [[0, 0, 0], [1.25, 1.25, -1.25], [1000, 2000, 3000]]
    w = [[1, -.125, 0], [.01, .01, .01], [0, .2, -.001]]
    check(model(knots, w, scale=2.5), (5, 3, 71), (-2, -1, -34))


def test_near_terms_too_large_for_signed_fixed_point():
    # Each weighted distance alone would overflow the fixed-point sum.
    w = 2.0**33
    knots = [[1, 0, 0], [-1, 0, 0]]
    check(model(knots, [[w, -w, 0], [w, w, w]]), (1, 1, 5), (0, 0, -2))


@pytest.mark.parametrize("z", [-.5, .5, np.nextafter(.5, 0)])
def test_zero_radius_uses_exact_tie_rule(z):
    check(model([[0., 0., 0.]], [[1., 2., 3.]], shift=(0, 0, z)), (1, 1, 1))


def test_no_positive_clearance_at_coincident_knot():
    # Zero slope for the central knot would place the two outer
    # neighbors in the wrong cells.
    d = model([[1, 0, 0]], [[.75, -.6, .5]])
    check(d, (1, 1, 3))


def test_far_terms_near_an_integer_cell_boundary():
    rng = np.random.default_rng(521)
    for n in (1, 3, 17, 63, 64, 65, 127, 129):
        c = rng.normal([999, 1024, 4032], 120, size=(43, 3))
        w = rng.uniform(-.001, .001, size=c.shape)
        # Put a randomly chosen point close to an XYZ tie. Both
        # sides of the boundary must be handled by the same logic.
        start = rng.integers(-50, 50, 3)
        point = start[::-1] + [int(rng.integers(n)), 0, 0]
        value = (-cdist(point.astype(float)[None], c) @ w)[0]
        shift = np.floor(value) + .5 - value + np.array([1e-10, -1e-10, 3e-11])
        check(model(c, w, shift=shift), (3, 2, n), start)


def test_odd_length_rows_and_signed_translations():
    rng = np.random.default_rng(9860)
    for n in range(1, 66):
        shift = rng.normal(0, 100, 3)
        knots = rng.normal(10000, 200, size=(27, 3))
        weights = rng.normal(0, 1e-3, size=knots.shape)
        source = model(knots, weights, 7.25, shift=shift)
        check(source, (1, 7, n), (-100, -12, 17), (2, 3, 7))
