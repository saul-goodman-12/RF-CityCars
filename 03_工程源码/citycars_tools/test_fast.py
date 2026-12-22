# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Test the optional RGB implementation against the locked native path, including empty and clipped masks."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from citycars_refine.native import native_patches
from citycars_refine.roi import paste
from .fast import adjust_rgb, compact, packed_boxes


class FastTests(unittest.TestCase):
    """Check exact coverage and simulated-logit equivalence. Tests run on CPU without pretrained weights."""

    def setUp(self):
        self.rng = np.random.default_rng(1218)
        self.image = self.rng.integers(0, 256, (161, 313, 3), dtype=np.uint8)
        masks = np.zeros((12, 161, 313), np.uint8)
        masks[0, :24, :53] = 1
        masks[1, -45:, -70:] = 1
        masks[2, 100:103, 50:53] = 1
        masks[3, 22:23, 10:30] = 1
        masks[4, :3, :3] = 1
        masks[4, 0, 0] = 0
        masks[5, ::2, ::3] = 1
        masks[6, 28:92, 103:208] = 1
        masks[6, 50:60, 130:194] = 0
        masks[7] = masks[6]
        masks[8, 94:148, 30:54] = 1
        masks[9, 11:14, 17:123] = 1
        masks[10, 73:147, 28:45] = 1
        self.masks = masks
        self.raw = dict(masks=torch.from_numpy(masks.copy()).bool()[:,None], scores=torch.ones(12),
                        labels=torch.zeros(12, dtype=torch.int64), boxes=torch.zeros(12,4))
        self.raw["scores"][8] = .19
        self.raw["scores"][9] = .20
        self.raw["labels"][10] = 1

    def reference(self):
        weights = self.raw["scores"].numpy().copy()
        weights[self.raw["labels"].numpy() != 0] = 0
        return native_patches(self.image, self.masks, weights, use_neighbors=False)

    def test_compact_features(self):
        oracle = self.reference()
        compacted = compact(self.raw, self.image)
        self.assertGreater(len(oracle), 5)
        self.assertEqual([p.index for p in oracle], [i for i, _, _ in compacted])
        for ref, (_, box, item) in zip(oracle, compacted):
            x, y, r, b = ref.box
            self.assertEqual(ref.box, box)
            np.testing.assert_array_equal(item.mask, ref.mask[y:b,x:r])
            np.testing.assert_array_equal(item.features, ref.features)

    def test_output_bit_exact(self):
        oracle = self.reference()
        noise = self.rng.normal(size=(len(oracle),128,128)).astype('float32')
        expected = self.masks.copy()
        for p, d in zip(oracle, noise):
            expected[p.index] = paste(p,d)
        before = {k:x.clone() for k,x in self.raw.items() if k!="masks"}
        with patch("citycars_tools.fast.corrections", return_value=noise):
            n = adjust_rgb(self.raw,self.image,None,"rgb")
        self.assertEqual(len(oracle),n)
        np.testing.assert_array_equal(self.raw["masks"][:,0].numpy(),expected)
        for k,v in before.items():
            self.assertTrue(torch.equal(self.raw[k],v))

    def test_empty_and_no_eligible_mask(self):
        self.raw["scores"].zero_()
        self.assertEqual(adjust_rgb(self.raw,self.image,None,"rgb"),0)
        self.raw["scores"].fill_(1.)
        self.raw["masks"].zero_()
        self.assertEqual(adjust_rgb(self.raw,self.image,None,"rgb"),0)
        empty={k:v[:0] for k,v in self.raw.items()}
        self.assertEqual(compact(empty,self.image),[])

    def test_not_for_neighbour_model(self):
        with self.assertRaises(ValueError):
            adjust_rgb(self.raw,self.image,None,"rival")

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            compact(self.raw,self.image[:150])

    def test_many_box_extents(self):
        for h,w in ((1,1),(27,51),(256,293),(384,1000)):
            masks = np.zeros((37,h,w), np.uint8)
            for i,m in enumerate(masks):
                if i%7:
                    a,b=sorted(self.rng.integers(0,h+1,2))
                    c,d=sorted(self.rng.integers(0,w+1,2))
                    m[a:b,c:d]=1
            got=packed_boxes(torch.from_numpy(masks).bool())
            self.assertEqual(got,[cv2.boundingRect(m) for m in masks])
