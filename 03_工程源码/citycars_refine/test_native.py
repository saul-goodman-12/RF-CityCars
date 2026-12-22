# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Ensure the live path reproduces the fully serialized experimental features."""
import unittest

import numpy as np

from citycars_lab.encoding import pack_image
from citycars_lab.subsets import decode
from .native import native_patches
from .roi import candidates, paste
from .test_roi import street


class TestNative(unittest.TestCase):
    """Validate both matching logic and image content, including non-square sizes."""

    def test_boundary_and_duplicates(self) -> None:
        """The clipped edge, duplicate and empty-mask cases are prominent failure modes."""
        image, detections = street()
        detections.append(dict(detections[0], score=.72))
        full = candidates(image, detections)
        raw = native_patches(image, np.stack([decode(p) for p in detections]),
                             np.asarray([p["score"] for p in detections]))
        self.assertEqual(len(raw), 3)
        for p, q in zip(full, raw):
            self.assertEqual((p.index, p.box), (q.index, q.box))
            np.testing.assert_array_equal(p.features, q.features)
            np.testing.assert_array_equal(p.mask, q.mask)

    def test_random_scenes(self) -> None:
        """Exact floating and integer paths on many crop extents with 40 percent horizontal overlap."""
        rng = np.random.default_rng(123)
        rgb = rng.integers(0, 256, (150, 285, 3), dtype=np.uint8)
        masks = np.zeros((10, 150, 285), dtype=np.uint8)
        for i, mask in enumerate(masks):
            mask[20:110, 23*i:23*i+39] = 1
            mask[30+i:53, 23*i+5:23*i+25] = 0
        masks[-1] = masks[-2]
        scores = np.linspace(.15, .97, len(masks))
        head = pack_image(15, 0, np.zeros(len(masks)), scores, np.zeros((len(masks), 4)), masks)
        full = candidates(rgb, head)
        direct = native_patches(rgb, masks, scores)
        self.assertEqual(len(direct), len(full))
        for p, q in zip(full, direct):
            self.assertEqual(p.box, q.box)
            np.testing.assert_array_equal(p.features, q.features)
            delta = rng.normal(size=(128, 128)).astype(np.float32)
            np.testing.assert_array_equal(paste(p, delta), paste(q, delta))

    def test_no_region(self) -> None:
        """Nothing to refine for a negative frame."""
        rgb, _ = street()
        result = native_patches(rgb, np.zeros((0, 54, 120), np.uint8), np.empty(0))
        self.assertEqual(result, [])
