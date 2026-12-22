# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""A car pair is not an independent scene. Validate matching denominators."""
import unittest

import numpy as np

from .comparisons import pair_summary, paired_ap


def block(perfect: bool) -> dict:
    """One eligible car per image."""
    return {"scores": np.array([0.99]), "tp": np.full((10, 1), perfect),
            "fp": np.full((10, 1), not perfect), "n": 1}


class TestContrasts(unittest.TestCase):
    """Keep all images, not only well predicted ones."""

    def test_arbitrary_names(self) -> None:
        """A perfect model gains 100 points over a model with zero matches."""
        arms = {"D": {1: block(False), 2: block(False)}, "E": {1: block(True), 2: block(True)}}
        delta = paired_ap(arms, [1, 2], 20)
        self.assertIn("E-D", delta)
        self.assertAlmostEqual(delta["E-D"]["estimate"], 1.)
        np.testing.assert_allclose(delta["E-D"]["interval"], [1., 1.])

    def test_equal_uncertainty(self) -> None:
        """Paired observations have exactly zero difference if inputs are equal."""
        blocks = {1: block(True), 2: block(False)}
        out = paired_ap({"plain": blocks, "local": blocks}, [1, 2], 50)
        self.assertIn("local-plain", out)
        self.assertEqual(out["local-plain"]["interval"], [0., 0.])

    def test_mismatch(self) -> None:
        """A different number of positives must invalidate a contrast."""
        with self.assertRaises(ValueError):
            paired_ap({"B": {1: block(True)}, "R": {1: dict(block(True), n=2)}}, [1], 10)

    def test_denominator(self) -> None:
        """The error comparison is conditional, pair recall includes missed pairs."""
        records = [
            {"image_id": 1, "arms": {"B": {"count": 2, "error": .3}, "R": {"count": 2, "error": .1}}},
            {"image_id": 2, "arms": {"B": {"count": 1, "error": None}, "R": {"count": 2, "error": .9}}},
            {"image_id": 2, "arms": {"B": {"count": 0, "error": None}, "R": {"count": 0, "error": None}}},
        ]
        out = pair_summary(records, "B", "R", 100)
        self.assertIn("common", out)
        self.assertEqual(out["common"], 1)
        self.assertAlmostEqual(out["recall"]["estimate"], 1/3)
        self.assertAlmostEqual(out["error"]["estimate"], -.2)
        self.assertEqual(out["pairs"], 3)
        self.assertEqual(out["images"], 2)

    def test_no_joint(self) -> None:
        """No jointly observed pair is not a zero-error result."""
        record = {"image_id": 1, "arms": {"D": {"count": 0, "error": None}, "E": {"count": 2, "error": 0.}}}
        out = pair_summary([record], "D", "E", 10)
        self.assertIn("error", out)
        self.assertIsNone(out["error"])
