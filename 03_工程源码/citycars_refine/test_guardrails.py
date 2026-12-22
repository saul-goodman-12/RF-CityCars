# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Additional negative controls for output preservation and timing comparisons."""
import unittest

from .apply import fixed_detections
from .benchmark import summarize
from .data import dataset
from .patches import build
from .verify_results import detection_digest


class TestOutputs(unittest.TestCase):
    """A refiner may not exploit scores, image order, dropped detections or label leakage."""

    def setUp(self) -> None:
        self.d = {"category_id": 1, "image_id": 7, "score": .72, "bbox": [0, 0, 10, 15]}

    def test_digest(self) -> None:
        """Mask-only changes do not change the detection digest."""
        before = [{"image_id": 7, "predictions": [self.d]}]
        updated = [{"image_id": 7, "predictions": [dict(self.d, segmentation={"counts": "unused"})]}]
        self.assertEqual(detection_digest(before), detection_digest(updated))

    def test_score_change(self) -> None:
        with self.assertRaises(ValueError):
            fixed_detections([self.d], [dict(self.d, score=.721)])

    def test_filtered_detections(self) -> None:
        with self.assertRaises(ValueError):
            fixed_detections([self.d], [])

    def test_changed_order(self) -> None:
        first = dict(self.d, score=.99)
        with self.assertRaises(ValueError):
            fixed_detections([self.d, first], [first, self.d])

    def test_old_holdout(self) -> None:
        """The previous 200 frames are not a development or supervised split."""
        with self.assertRaises(ValueError):
            dataset("test")

    def test_no_confirm_training(self) -> None:
        with self.assertRaises(ValueError):
            build("confirm", "no", "forbidden")


class TestTiming(unittest.TestCase):
    """A valid cost comparison requires the same frame set."""

    def test_same_benchmark(self) -> None:
        rows = [{"rep": 1, "image_id": k, "name": arm, "ms": v+k, "peak_allocated_MiB": 200}
                for k in (1, 2) for arm, v in (("B", 20.), ("New", 36.))]
        table = summarize(rows, ["B", "New"])
        self.assertEqual(table["B"]["median_ms"], 21.5)
        self.assertEqual(table["New"]["median_ms"], 37.5)

    def test_missing_time(self) -> None:
        row = {"rep": 1, "image_id": 1, "name": "B", "ms": 50., "peak_allocated_MiB": 100}
        with self.assertRaises(ValueError):
            summarize([row, dict(row, name="New", image_id=2)], ["B", "New"])
