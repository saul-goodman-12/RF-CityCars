# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Check the annotation conversion on synthetic labels, not evaluation scenes."""
import unittest

import numpy as np

from citycars_lab.subsets import decode
from prepare_citycars import encode
from .holdout import car_ids


class TestHoldout(unittest.TestCase):
    """End-to-end frame conversion should retain all disconnected regions and ignore other categories."""

    def test_external_ids(self) -> None:
        """Only 26000-26999 and the group code 26 belong here."""
        im = np.array([[0, 25, 26000, 27000], [24, 26999, 26000, 26]], np.int32)
        self.assertEqual(car_ids(im), [26000, 26999, 26])

    def test_empty(self) -> None:
        """Preserve a scene without an annotated car."""
        self.assertEqual(car_ids(np.zeros((2, 4), np.int32)), [])

    def test_round_trip(self) -> None:
        """Check all pixels, x/y extent and crowd flags through the existing RLE encoder."""
        pixels = np.array([[26007, 0, 0, 26], [0, 0, 26007, 26]], np.int32)
        codes = car_ids(pixels)
        self.assertEqual(len(codes), 2)
        targets = [encode(pixels, k) for k in codes]
        self.assertEqual(targets[0]["bbox"], [0, 0, 3, 2])
        self.assertEqual([a["iscrowd"] for a in targets], [0, 1])
        for obj, key in zip(targets, codes):
            np.testing.assert_array_equal(decode(obj), pixels == key)
