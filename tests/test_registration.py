import json
from copy import deepcopy
from itertools import product

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from r2labels import Registration


def fixture():
    return dict(
        schema_version="1.3.0", fixed_volume="labels",
        moving_landmarks=[], fixed_landmarks=[],
        transformation_matrix=[[1, .05, 0, .4], [0, 1, 0, -.1], [.01, 0, 1, 0]],
        deformation=dict(
            model="thin-plate-spline", kernel="-r", centre=[3, 2, 1], scale=4,
            regularisation=.1, effective_parameters=6,
            control_points=[[1, 0, 3], [0, 2, 2], [3, 4, 1], [4, 0, 0]],
            weights=[[.2, 0, .4], [-1, .25, 1], [.5, .5, -1], [.25, 1, .2]],
            affine=[[1, 2, 3], [1, .5, 0], [-2, 1, 0], [0, .25, 0]],
        ),
    )


def direct(d, x):
    m = np.array(d["transformation_matrix"])
    b = d["deformation"]
    u = (x - np.array(b["centre"])) / b["scale"]
    c = (np.array(b["control_points"]) - b["centre"]) / b["scale"]
    return (x @ m[:, :3].T + m[:, 3] +
            (-cdist(u, c) @ b["weights"] + np.c_[np.ones(len(x)), u] @ b["affine"]))


def rounded(x):
    floor = np.floor(x)
    return (floor + (x - floor >= .5)).astype(np.int64)


def lattice(start, shape, step=(1, 1, 1)):
    idx = np.indices(shape, dtype=float).reshape(3, -1).T
    return np.ascontiguousarray((start + step * idx)[:, ::-1])


def test_xyzmoving_and_zyxindices_are_distinct(tmp_path):
    d = fixture()
    f = tmp_path / "transform.json"
    f.write_text(json.dumps(d))
    registration = Registration.load(f)
    assert registration.fixed_volume == "labels" and registration.deformed
    x = lattice((-1, 2, -3), (4, 6, 9), (3, 2, 1))
    y = direct(d, x)
    np.testing.assert_allclose(registration.points_xyz(x), y, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(registration.points_xyz(x[0]), y[0])
    addresses = registration.addresses((-1, 2, -3), (4, 6, 9), step_zyx=(3, 2, 1))
    np.testing.assert_array_equal(addresses.reshape(-1, 3), rounded(y)[:, ::-1])
    assert addresses.shape == (4, 6, 9, 3)
    assert registration.points_xyz(np.empty((0, 3))).shape == (0, 3)


def test_the_stored_inverse_has_its_own_weights():
    d = fixture()
    reg = Registration.from_dict(d)
    with pytest.raises(ValueError, match="no stored inverse"):
        reg.inverse()
    inv = deepcopy(d["deformation"])
    inv["weights"][0] = [-2, 1, 8]
    inv["centre"] = [3, 1, -2]
    inv["scale"] = 11
    d["deformation"]["inverse"] = inv
    back = Registration.from_dict(d).inverse()
    m = np.array(d["transformation_matrix"])
    b = np.linalg.inv(m[:, :3])
    ref = dict(transformation_matrix=np.c_[b, -b @ m[:, 3]], deformation=inv)
    x = lattice((1, -1, 2), (2, 3, 5))
    np.testing.assert_allclose(back.points_xyz(x), direct(ref, x), rtol=0, atol=1e-12)
    np.testing.assert_allclose(back.inverse().points_xyz(x), direct(d, x), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(back.addresses((1, -1, 2), (2, 3, 5)).reshape(-1, 3),
                                  rounded(direct(ref, x))[:, ::-1])


def test_chain_rounds_only_after_both_transforms():
    d = fixture()
    m = np.array([[0, -.25, 0, 3.49], [.25, 0, .012, 1.1], [.11, 0, .3, .5]])
    base = Registration.from_dict(d)
    after = Registration(m)
    combined = base.then(after)
    shape = (5, 3, 32)
    x = lattice((1, 2, 3), shape)
    y = direct(d, x)
    expected = rounded(y @ m[:, :3].T + m[:, 3])
    wrong = rounded(rounded(y) @ m[:, :3].T + m[:, 3])
    assert np.any(expected != wrong)
    got = combined.addresses((1, 2, 3), shape).reshape(-1, 3)[:, ::-1]
    np.testing.assert_array_equal(got, expected)
    with pytest.raises(ValueError):
        base.then(base)
    with pytest.raises(ValueError):
        combined.inverse()
    with pytest.raises(ValueError):
        combined.then(after)


@pytest.mark.parametrize("bad", ["model", "kernel", "scale", "weights", "control_points",
                                 "affine", "centre", "inverse"])
def test_broken_spline_must_not_silently_become_affine(bad):
    d = fixture()
    d["deformation"][bad] = {
        "model": "x", "kernel": "+r", "scale": 0, "weights": [],
        "control_points": [[1, 2]], "affine": np.zeros((3, 4)),
        "centre": [1, np.nan, 2], "inverse": {},
    }[bad]
    with pytest.raises(ValueError):
        Registration.from_dict(d)


def test_bad_docs_and_affine_only_versions():
    d = fixture()
    with pytest.raises(ValueError):
        Registration.from_dict(dict(d, schema_version="2.0.0"))
    with pytest.raises(ValueError):
        Registration.from_dict(dict(d, deformation=None))
    del d["deformation"]
    for version in ("1.0.0", "1.1.0", "1.2.0", "1.3.0"):
        reg = Registration.from_dict(dict(d, schema_version=version))
        assert not reg.deformed
        x = np.array([3., 8., -4.])
        np.testing.assert_allclose(reg.inverse().points_xyz(reg.points_xyz(x)), x)
    for key in d:
        faulty = d.copy()
        del faulty[key]
        with pytest.raises(ValueError):
            Registration.from_dict(faulty)


@pytest.mark.parametrize("sigma", [1e-4, .12, 3.0])
def test_crossing_control_centres_and_tile_edges(sigma):
    rng = np.random.default_rng(421)
    d = fixture()
    shape = (3, 11, 139)
    origin = (-7, 15, 18)
    step = (3, 5, 1)
    q = lattice(origin, shape, step)
    knots = rng.normal(1000, 1e4, size=(32, 3))
    knots[:3] = q[[0, 126, -1]]
    d["deformation"].update(control_points=knots, weights=rng.normal(0, sigma, size=knots.shape),
                            scale=73.11, centre=knots[1])
    reg = Registration.from_dict(d)
    expected = rounded(direct(d, q))
    knots[:] = 0
    got = reg.addresses(origin, shape, step_zyx=step)
    np.testing.assert_array_equal(got.reshape(-1, 3)[:, ::-1], expected)
    for z, y, x in product((0, 2), (0, 9), (0, 63, 64, 127, 138)):
        xyz = (np.array(origin) + step * np.array([z, y, x]))[::-1]
        np.testing.assert_array_equal(got[z, y, x], rounded(reg.points_xyz(xyz))[::-1])
