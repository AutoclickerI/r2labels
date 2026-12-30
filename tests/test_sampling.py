from itertools import product

import numpy as np
import pytest

from r2labels import Registration

IDENTITY = np.eye(4)[:3]


def translated(x=0.0, y=0.0, z=0.0):
    mat = IDENTITY.copy()
    mat[:, 3] = (x, y, z)
    return Registration(mat)


@pytest.mark.parametrize(("x", "index"), [
    (-1.5, -1), (np.nextafter(-.5, -1), -1), (-.5, 0), (-.49, 0),
    (np.nextafter(.5, 0), 0), (.5, 1), (np.nextafter(.5, 1), 1),
    (1.5, 2), (2.5, 3),
])
def test_ties_up_and_negative_neighbours(x, index):
    labels = np.array([[[7, 11, 15]]], dtype=np.uint8)
    reg = translated(x)
    start, shape = (0, 0, 0), (1, 1, 1)
    address = reg.addresses(start, shape)
    assert address[0, 0, 0].tolist() == [0, 0, index]
    patch = reg.read(labels, start, shape, fill=99)
    inside = 0 <= index < 3
    assert patch.valid.item() == inside
    assert patch.values.item() == (labels[0, 0, index] if inside else 99)


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.int8, np.uint16, np.int16,
                                   np.uint32, np.int32, np.uint64, np.int64, ">u2", "<i4"])
def test_integer_labels_and_mask(dtype):
    ty = np.dtype(dtype)
    top = 1 if ty.kind == "b" else np.iinfo(ty).max
    slab = np.zeros((65, 7, 71), dtype=ty)
    slab[1::2, :, ::3] = top
    labels = slab[:, ::-1, :].transpose(2, 1, 0)
    reg = translated()
    start = (-2, -1, -3)
    patch = reg.read(labels, start, (76, 11, 70), fill=1)
    expected = np.ones((76, 11, 70), dtype=ty)
    inside = np.zeros(expected.shape, dtype=bool)
    where = np.s_[2:73, 1:8, 3:68]
    expected[where], inside[where] = labels, True
    np.testing.assert_array_equal(patch.values, expected)
    np.testing.assert_array_equal(patch.valid, inside)
    assert patch.values.dtype == ty and patch.valid.dtype == np.bool_
    assert not np.shares_memory(patch.values, labels)


def test_unknown_and_outside_are_independent():
    src = np.array([[[0, 255, 128, 0]]], dtype=np.uint8)
    patch = translated().read(src, (0, 0, -1), (1, 1, 6))
    assert patch.values.ravel().tolist() == [0, 0, 255, 128, 0, 0]
    assert patch.valid.ravel().tolist() == [False, True, True, True, True, False]


class VirtualVolume:
    shape = (2**33 + 10, 2**34, 2**32)
    dtype = np.dtype("uint16")

    def __init__(self):
        self.requests = []

    def __getitem__(self, key):
        self.requests.append(key)
        dims = tuple(i.stop - i.start for i in key)
        assert all(0 <= i.start < i.stop <= n for i, n in zip(key, self.shape))
        assert np.prod(dims) * self.dtype.itemsize <= 8 * 1024**2
        axes = [np.arange(i.start, i.stop, dtype=np.int64) for i in key]
        z, y, x = np.ix_(*axes)
        return ((10 * x + y - 100 * z) % 65535).astype(self.dtype)


def test_large_sparse_read_is_bounded():
    labels = VirtualVolume()
    start = (2**33 - 7, 148, 5)
    step = (3, 1_000_000, 2_000_000)
    shape = (7, 2, 3)
    patch = translated().read(labels, start, shape, step_zyx=step, fill=45)
    assert 1 < len(labels.requests) <= np.prod(shape)
    for i in product(*(range(n) for n in shape)):
        z, y, x = [a + s * k for a, s, k in zip(start, step, i)]
        valid = z < labels.shape[0]
        assert patch.valid[i] == valid
        assert patch.values[i] == ((10 * x + y - 100 * z) % 65535 if valid else 45)


def test_no_request_for_empty_or_all_invalid_source():
    labels = VirtualVolume()
    result = translated().read(labels, (-5, -5, -5), (3, 3, 3), fill=8)
    assert not labels.requests and not result.valid.any() and (result.values == 8).all()
    result = translated().read(np.zeros((1, 0, 2), np.int8), (0, 0, 0), (2, 2, 2))
    assert not result.valid.any()


def test_distant_label_and_overflow():
    tiny = (1, 1, 1)
    assert translated(2.**48).addresses((0, 0, 0), tiny)[0, 0, 0, 2] == 2**48
    for x in [2.**63, -(2.**64), 1e180]:
        with pytest.raises(OverflowError):
            translated(x).addresses((0, 0, 0), tiny)
    for x in [np.inf, np.nan]:
        with pytest.raises(ValueError):
            translated(x)


def test_shear_flip_and_irregular_tiling():
    labels = np.arange(10 * 79 * 137, dtype=np.int32).reshape(10, 79, 137)
    m = np.array([[-1, .13, .3, 130.5], [.15, 1, .1, -1.5], [0, 0, 1, 0]])
    reg = Registration(m)
    start, shape, step = (-1, -12, -5), (6, 67, 135), (2, 1, 1)
    out = reg.read(labels, start, shape, step_zyx=step, fill=-1)
    points = np.indices(shape, dtype=float).reshape(3, -1).T * step + start
    y = points[:, ::-1].copy() @ m[:, :3].T + m[:, 3]
    r = (np.floor(y) + (y - np.floor(y) >= .5)).astype(np.int64)[:, ::-1]
    valid = ((r >= 0) & (r < labels.shape)).all(axis=1)
    plain = np.full(len(r), -1, np.int32)
    plain[valid] = labels[tuple(r[valid].T)]
    np.testing.assert_array_equal(out.valid, valid.reshape(shape))
    np.testing.assert_array_equal(out.values, plain.reshape(shape))


def test_bad_inputs_are_not_truncated():
    reg = translated()
    origin, shape = (0, 0, 0), (2, 2, 2)
    for bad in [(1, 1), (2, 3, 4, 5), (1., 2, 3), (True, 2, 3), (2**55, 2, 3)]:
        with pytest.raises(ValueError):
            reg.addresses(bad, shape)
    for bad in [(1, 0, 2), (-1, 3, 7)]:
        with pytest.raises(ValueError):
            reg.addresses(origin, bad)
        with pytest.raises(ValueError):
            reg.addresses(origin, shape, step_zyx=bad)
    with pytest.raises(ValueError):
        reg.read(np.zeros(shape, dtype=np.uint8), origin, shape, fill=-1)
    with pytest.raises(TypeError):
        reg.read(np.zeros(shape, dtype=float), origin, shape)
    with pytest.raises(ValueError):
        reg.read(np.zeros((2, 2), dtype=np.uint8), origin, shape)
