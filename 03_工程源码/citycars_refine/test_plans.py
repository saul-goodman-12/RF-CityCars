# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Controls should correspond to the same data and procedure."""
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from .plans import compare_runs, fresh


class TestPlans(unittest.TestCase):
    """Isolate run records on a temporary disk."""

    def setUp(self) -> None:
        """Create an unused root for every assertion."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_no_reuse(self) -> None:
        """An existing result must not be overwritten."""
        dest = fresh("E42", self.folder)
        self.assertTrue(dest.is_dir())
        with self.assertRaises(FileExistsError):
            fresh("E42", self.folder)

    def test_no_escape(self) -> None:
        """User-supplied paths cannot escape the experiment root."""
        with self.assertRaises(ValueError):
            fresh("../escape", self.folder)

    def fixture_run(self, group: str, order: str) -> Path:
        """Write a miniature completed training log."""
        dest = self.folder / group
        dest.mkdir()
        rec = {"completed": True, "initial_model_sha256": "initial", "data_sha256": "ds",
               "annotations": {"train": "train", "valid": "valid"}, "source_weights_sha256": "w",
               "steps": 150, "mode": group}
        cfg = {"train_config": {"seed": 42, "epochs": 1, "batch_size": 2, "grad_accum_steps": 2,
                                "lr": 1e-5, "run_test": False}, "model_config": {"resolution": 384}}
        row = {"epoch": 1, "order_sha256": order, "images_seen": 600, "images_unique": 600,
               "val/segm_mAP_50_95": 0.35}
        (dest / "best.pt").write_bytes(b"w")
        for name, item in [("best.json", dict(row, sha256=sha256(b"w").hexdigest())),
                           ("training_config.json", cfg), ("run_summary.json", rec), ("history.jsonl", row)]:
            (dest / name).write_text(json.dumps(item), encoding="utf8")
        return dest

    def test_matched(self) -> None:
        """Different interventions must still allow a fair paired comparison."""
        pair = compare_runs(self.fixture_run("D", "same"), self.fixture_run("E", "same"))
        self.assertEqual(pair["epochs"], 1)

    def test_reject_changed_order(self) -> None:
        """The same seed alone is insufficient."""
        with self.assertRaisesRegex(ValueError, "order"):
            compare_runs(self.fixture_run("D", "abcd"), self.fixture_run("E", "bcda"))

    def test_reject_corrupt_checkpoint(self) -> None:
        """A stale file with the right name cannot count as best."""
        wrong = self.fixture_run("D", "same")
        (wrong / "best.pt").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "best"):
            compare_runs(wrong, self.fixture_run("E", "same"))
