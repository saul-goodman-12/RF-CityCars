# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Test the separation of labels from crop selection, and coordinate fidelity."""
import unittest

import numpy as np

from citycars_lab.encoding import pack_image, pack_mask
from citycars_lab.subsets import decode
from .roi import candidates, assign, paste, update


def street() -> tuple[np.ndarray, list]:
    """Synthetic partial overlap, an empty mask and a low score."""
    rgb = np.zeros((54, 120, 3), dtype=np.uint8)
    rgb[:, :, 1] = 210
    masks = np.zeros((4, *rgb.shape[:2]), np.uint8)
    masks[0, :25, :30] = 1
    masks[1, 6:29, 24:41] = 1
    masks[3, 9:20, 48:62] = 1
    scores = np.array([.9, .8, .7, .001])
    boxes = np.array([[0, 0, 30, 25], [24, 6, 41, 29], [17, 12, 27, 24], [48, 9, 62, 20]])
    return rgb, pack_image(7, 0, np.zeros(4), scores, boxes, masks)


class TestCrop(unittest.TestCase):
    """Ensure no ground truth is needed to build patches."""

    def test_no_leakage_and_clipping(self) -> None:
        """A car touching the upper and left borders has a clipped crop."""
        patches = candidates(*street())
        self.assertEqual([p.index for p in patches], [0, 1])
        self.assertEqual(patches[0].box[:2], (0, 0))
        self.assertEqual(patches[0].features.shape, (128, 128, 6))
        self.assertTrue(np.all(patches[0].features[:, :, 1] == 210))

    def test_other_vehicle_excludes_self(self) -> None:
        """No self-evidence even when one vehicle covers the entire crop."""
        rgb, preds = street()
        self.assertEqual(len(candidates(rgb, preds[:1])), 1)
        self.assertEqual(int(candidates(rgb, preds[:1])[0].features[:, :, 5].max()), 0)
        self.assertGreater(int(candidates(rgb, preds)[0].features[:, :, 5].max()), 0)

    def test_empty(self) -> None:
        """A valid negative image doesn't create any fake car candidate."""
        rgb, _ = street()
        self.assertEqual(candidates(rgb, []), [])
        self.assertEqual(update([], [], np.zeros((0, 128, 128))), [])

    def test_zero_residual_exact_identity(self) -> None:
        """Avoid accidental AP changes from a down-up round trip."""
        rgb, pred = street()
        patches = candidates(rgb, pred)
        self.assertEqual(len(patches), 2)
        for p in patches:
            np.testing.assert_array_equal(paste(p, np.zeros((128, 128), np.float32)), decode(pred[p.index]))

    def test_geometry_only(self) -> None:
        """Prediction order, scores, boxes and untouched predictions stay fixed."""
        rgb, pred = street()
        patches = candidates(rgb, pred)
        delta = np.zeros((2, 128, 128), dtype=np.float32)
        delta[0, 16:60, 26:40] = -8
        out = update(pred, patches, delta)
        self.assertNotEqual(pred[0]["segmentation"], out[0]["segmentation"])
        self.assertEqual(out[1:], pred[1:])
        for p, q in zip(pred, out):
            for key in ("image_id", "category_id", "score", "bbox"):
                self.assertEqual(p[key], q[key])
            mask, strip = pack_mask(decode(q))
            self.assertEqual(q["inner_strip"], strip)
            self.assertEqual(q["segmentation"], mask)

    def test_invalid_throws(self) -> None:
        """Do not silently discard invalid outputs."""
        rgb, pred = street()
        with self.assertRaises(ValueError):
            update(pred, candidates(rgb, pred), np.full((2, 128, 128), np.nan))

    def test_assign_no_crowd_or_duplicate(self) -> None:
        """Ground-truth matching is restricted to supervised training targets."""
        rgb, pred = street()
        pred += [dict(pred[0], score=.85)]
        objects = [dict(pred[i], id=i+1, iscrowd=i) for i in range(2)]
        matches = assign(objects, pred, candidates(rgb, pred))
        self.assertEqual(len(matches), 1)
        self.assertEqual(next(iter(matches.values()))["id"], 1)

    def test_duplicate_not_another_car(self) -> None:
        """A duplicate query must not make the same object its own neighbour."""
        rgb, preds = street()
        patches = candidates(rgb, [preds[0], dict(preds[0], score=.66)])
        self.assertEqual(len(patches), 2)
        self.assertFalse(patches[0].features[:, :, 5].any())

    def test_refinement_budget_only(self) -> None:
        """A weak candidate stays in the results without consuming a refinement slot."""
        rgb, preds = street()
        low = [dict(preds[0], score=.19)]
        patches = candidates(rgb, low)
        self.assertEqual(len(patches), 0)
        self.assertEqual(update(low, patches, np.empty((0, 128, 128))), low)

    def test_prefer_confident_duplicate(self) -> None:
        """Tie-breaking should teach the candidate which actually comes first in evaluation."""
        rgb, preds = street()
        proposals = [dict(preds[0], score=.25), preds[0]]
        obj = [dict(preds[0], id=43, iscrowd=0)]
        matches = assign(obj, proposals, candidates(rgb, proposals))
        self.assertEqual(list(matches), [1])
