import hashlib
import json

import numpy as np
import pytest

from r2labels.__main__ import main


def data(tmp_path):
    trans = tmp_path / "transform.json"
    trans.write_text(json.dumps(dict(schema_version="1.0.0", fixed_volume="target",
                                    moving_landmarks=[], fixed_landmarks=[],
                                    transformation_matrix=[[1, 0, 0, -.5], [0, 1, 0, 0],
                                                           [0, 0, 1, 0]])))
    image = np.arange(18, dtype=np.uint16).reshape(2, 3, 3)
    labels = np.array([[[0, 7], [1, 3], [0, 255]]], np.uint8)
    np.save(tmp_path / "labels.npy", labels)
    np.save(tmp_path / "image.npy", image)
    out = tmp_path / "test.npz"
    args = [str(trans), str(tmp_path / "labels.npy"), str(out),
            "--start", "0", "0", "0", "--shape", "1", "2", "3"]
    return trans, image, labels, out, args


def test_crop_with_native_image(tmp_path):
    trans, image, labels, out, args = data(tmp_path)
    main(args + ["--step", "1", "2", "1", "--image", str(tmp_path / "image.npy")])
    with np.load(out, allow_pickle=False) as z:
        assert z["transform_sha256"].item() == hashlib.sha256(trans.read_bytes()).hexdigest()
        np.testing.assert_array_equal(z["labels"][..., :2], labels[:, ::2, :])
        assert z["labels"].dtype == labels.dtype and z["valid"].dtype == np.bool_
        assert z["valid"][..., :2].all() and not z["valid"][..., 2].any()
        np.testing.assert_array_equal(z["image"], image[:1, ::2, :])
    original = out.read_bytes()
    with pytest.raises(SystemExit):
        main(args)
    assert out.read_bytes() == original


def test_cli_inverse_and_chain(tmp_path):
    trans, _, labels, out, args = data(tmp_path)
    main(args + ["--inverse", "--then", str(trans), "--fill", "19"])
    with np.load(out, allow_pickle=False) as z:
        assert z["inverse"].item() is True and z["then_sha256"] == z["transform_sha256"]
        np.testing.assert_array_equal(z["labels"][..., :2], labels[:, :2, :])
        assert (z["labels"][..., 2] == 19).all()


def test_reject_wrapped_image_index(tmp_path):
    _, _, _, out, args = data(tmp_path)
    args[4] = "-1"
    with pytest.raises(SystemExit):
        main(args + ["--image", str(tmp_path / "image.npy")])
    assert not out.exists()
