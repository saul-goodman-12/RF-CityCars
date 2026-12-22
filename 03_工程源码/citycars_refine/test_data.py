# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Do not allow missed frames or accidental train/development overlap to bias results."""
import json
import tempfile
import unittest
from pathlib import Path

from .data import read_rows, verify_images


class TestIsolation(unittest.TestCase):
    """Independent checks on data used for COCO scores."""

    def setUp(self) -> None:
        """Use distinct images and a deliberately empty frame."""
        self.doc = {"images": [{"id": 1, "file_name": "i.png"}, {"id": 2, "file_name": "j.png"}],
                    "categories": [{"id": 1, "name": "car"}], "annotations": []}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "rows.jsonl"

    def test_forbidden(self) -> None:
        """Match the Windows file naming convention."""
        with self.assertRaisesRegex(ValueError, "overlap"):
            verify_images(self.doc, {"I.png"})

    def test_duplicate_file(self) -> None:
        """IDs alone cannot detect a reused frame."""
        self.doc["images"][1]["file_name"] = "i.png"
        with self.assertRaises(ValueError):
            verify_images(self.doc, set())

    def test_duplicate_id(self) -> None:
        """Ambiguous IDs are not valid for COCO evaluation."""
        self.doc["images"][1]["id"] = 1
        with self.assertRaises(ValueError):
            verify_images(self.doc, set())

    def test_single_class(self) -> None:
        """Accidentally using another category would distort the result."""
        self.doc["categories"][0]["name"] = "truck"
        with self.assertRaises(ValueError):
            verify_images(self.doc, set())

    def test_skip(self) -> None:
        """Omitting an empty image must never go unnoticed."""
        self.path.write_text(json.dumps({"image_id": 1, "predictions": []}))
        with self.assertRaises(ValueError):
            read_rows(self.path, [1, 2])

    def test_empty_predictions(self) -> None:
        """A legitimate empty prediction is different from missing evaluation."""
        row = {"image_id": 10, "predictions": []}
        self.path.write_text(json.dumps(row))
        self.assertEqual(read_rows(self.path, [10]), [row])

    def test_wrong_mapping(self) -> None:
        """Predicting a different frame must not count."""
        self.path.write_text(json.dumps({"image_id": 10, "predictions": [{"image_id": 9, "category_id": 1}]}))
        with self.assertRaises(ValueError):
            read_rows(self.path, [10])
