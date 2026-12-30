"""A PyTorch dataset over moving-grid patch starts, with process-local Zarr handles.

Run alongside paris.py in a Villa environment. No training split is
implied by the example coordinates.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from vc_reader.reader import open_node


class PairedCrops(Dataset):
    def __init__(self, image_url, label_url, registration, starts_zyx, shape_zyx):
        self.image_url = image_url
        self.label_url = label_url
        self.warp = registration
        self.starts = tuple(tuple(x) for x in starts_zyx)
        self.shape = tuple(shape_zyx)
        self._handles = None

    def __len__(self):
        return len(self.starts)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = None
        return state

    def __getitem__(self, index):
        pid = os.getpid()
        if self._handles is None or self._handles[0] != pid:
            self._handles = (pid, open_node(self.image_url, auth=None), open_node(self.label_url))
        _, image, labels = self._handles
        pos = self.starts[index]
        if len(pos) != 3 or len(self.shape) != 3 or len(image.shape) != 3:
            raise ValueError("image and crop must be three-dimensional")
        if any(p < 0 or s <= 0 or p + s > n for p, s, n in zip(pos, self.shape, image.shape)):
            raise IndexError("image crop is outside the scan")
        ct = np.array(image[tuple(slice(p, p+s) for p, s in zip(pos, self.shape))], copy=True)
        if ct.shape != self.shape:
            raise ValueError("incomplete image read")
        patch = self.warp.read(labels, pos, self.shape)
        return {
            "image": torch.from_numpy(ct[None]),
            "labels": torch.from_numpy(patch.values[None]),
            "valid": torch.from_numpy(patch.valid[None]),
            "start_zyx": torch.tensor(pos, dtype=torch.int64),
        }


def main():
    from paris import BEND, FIBERS, IMAGE, LABELS, SHAPE, START, registration

    image_to_april = registration(BEND, "e381d6e25bb889cff7e0566fe2d51d8b81106ba204cff30147792fd5d4150672")
    april_to_labels = registration(FIBERS, "d9443fc545b5e53cec50b1e65a284679ba18c4293cd3efa354b939d0b2c477c4")
    dataset = PairedCrops(IMAGE, LABELS, image_to_april.then(april_to_labels),
                          [START, (11134, 8071, 23009)], SHAPE)
    loader = DataLoader(dataset, batch_size=2, num_workers=1, multiprocessing_context="spawn")
    for batch in loader:
        for key, value in batch.items():
            print(key, tuple(value.shape), value.dtype)
        # Mask padded space before computing a training loss. A valid label
        # of zero is distinct from an out-of-bounds sample.
        print("In bounds", int(batch["valid"].sum()))
        print("Foreground", int(((batch["labels"] > 0) & batch["valid"]).sum()))


if __name__ == "__main__":
    main()
