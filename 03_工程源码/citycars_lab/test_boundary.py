# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Citycars course extension, December 2026. See README for provenance.
"""Independent controls for instance identity, sampled weights and gradients."""

import unittest

import cv2
import numpy as np
import torch
from rfdetr.models.criterion import SetCriterion
from torch.nn import functional as F

from .boundary import BoundaryCriterion, bands, weighted_ce


def disks(mask: np.ndarray, radius: int, erode: bool = False) -> np.ndarray:
    """Use OpenCV as a separate binary morphology reference."""
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    kernel = ((x*x+y*y) <= radius**2).astype(np.uint8)
    op = cv2.erode if erode else cv2.dilate
    return op(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def toy() -> torch.Tensor:
    """Two cars with one empty column and a distant third car."""
    masks = torch.zeros(3, 42, 68, dtype=torch.bool)
    masks[0, 10:26, 4:18] = True
    masks[1, 10:26, 19:33] = True
    masks[2, 10:26, 50:65] = True
    return masks


def criterion() -> SetCriterion:
    """Make the unmodified upstream loss for direct comparisons without Hungarian matching."""
    return SetCriterion(num_classes=1, matcher=torch.nn.Identity(), weight_dict={},
                        focal_alpha=.25, losses=["masks"], mask_point_sample_ratio=2)


class TestBands(unittest.TestCase):
    """Boundary regions are defined on GT instances, independently of prediction matches."""

    def test_empty(self) -> None:
        """No instances means empty masks, without allocation errors."""
        self.assertEqual(tuple(bands(toy()[:0], "near").shape), (0,42,68))

    def test_single(self) -> None:
        """An isolated car has a non-empty full band but no near band."""
        self.assertGreater(bands(toy()[:1], "all").sum().item(), 0)
        self.assertFalse(bands(toy()[:1], "near").any())

    def test_facing_only(self) -> None:
        """Keep facing sides, excluding remote and outward-facing sides."""
        b = bands(toy(), "near")
        self.assertTrue(b[0, 15, 17] and b[1, 15, 19])
        self.assertFalse(b[0, 15, 4] or b[1, 15, 32] or b[2].any())
        self.assertFalse((b & ~bands(toy(), "all")).any())

    def test_crowd(self) -> None:
        """Crowds cannot be neighbours or training targets."""
        self.assertFalse(bands(toy(), "near", torch.tensor([0,1,0])).any())

    def test_reference(self) -> None:
        """Test all pixels including diagonal boundaries, holes and the image border."""
        m = toy()
        m[0, :7, :13] = True
        m[1, 14, 25] = False
        m[2, 1:10, 15:22] = True
        masks = m.numpy()
        rings = np.stack([disks(x,2) ^ disks(x,2,True) for x in masks])
        other = np.stack([disks(np.delete(masks,i,axis=0).any(0),4) for i in range(len(m))])
        np.testing.assert_array_equal(bands(m,"all").numpy(), rings)
        np.testing.assert_array_equal(bands(m,"near").numpy(), rings & other)


class TestCriterion(unittest.TestCase):
    """Prove the new method changes only sampled mask BCE."""

    def test_manual_bce(self) -> None:
        """Two different weight sums must be normalized per instance."""
        logits = torch.tensor([[0., 2.], [-1., 3.]], requires_grad=True)
        labels = torch.zeros_like(logits)
        select = torch.tensor([[1, 0], [0, 0]],dtype=torch.bool)
        loss = weighted_ce(logits, labels, select, torch.tensor(2.), 3.)
        values = F.softplus(logits)
        expected = ((3*values[0,0]+values[0,1])/4 + values[1].mean())/2
        torch.testing.assert_close(loss,expected)
        loss.backward()
        expected_grad = torch.sigmoid(logits.detach()) * torch.tensor([[.375,.125],[.25,.25]])
        torch.testing.assert_close(logits.grad, expected_grad)

    def test_upstream_equivalence(self) -> None:
        """Sampling order, dense BCE, gradients and Dice agree at weight one."""
        raw = criterion()
        new = BoundaryCriterion(raw,"near",1.)
        outputs = {"pred_masks":torch.randn(1,3,42,68,requires_grad=True)}
        targets = [{"masks":toy()}]
        idx = [(torch.tensor([2,0,1]), torch.tensor([1,2,0]))]
        torch.manual_seed(15)
        a = raw.loss_masks(outputs, targets, idx, torch.tensor(3.))
        torch.manual_seed(15)
        b = new.loss_masks(outputs, targets, idx, torch.tensor(3.))
        for k in a:
            torch.testing.assert_close(a[k],b[k])
        torch.testing.assert_close(torch.autograd.grad(sum(a.values()),outputs["pred_masks"])[0],
                                   torch.autograd.grad(sum(b.values()),outputs["pred_masks"])[0])

    def test_matched_sparse(self) -> None:
        """Multiple images with empty first image and sparse RF-DETR representation."""
        raw = criterion()
        new = BoundaryCriterion(raw,"all",3.)
        pred = {"spatial_features":torch.randn(2,4,42,68,requires_grad=True),
                "query_features":torch.randn(2,3,4,requires_grad=True),"bias":torch.tensor(-1.3,requires_grad=True)}
        targets = [{"masks":toy()[:0]},{"masks":toy()}]
        empty = torch.zeros(0,dtype=torch.long)
        idx = [(empty,empty),(torch.tensor([1,2,0]),torch.tensor([0,2,1]))]
        torch.manual_seed(5)
        a = raw.loss_masks({"pred_masks":pred},targets,idx,torch.tensor(3.))
        torch.manual_seed(5)
        b = new.loss_masks({"pred_masks":pred},targets,idx,torch.tensor(3.))
        torch.testing.assert_close(a["loss_mask_dice"],b["loss_mask_dice"])
        self.assertGreater(abs(float((a["loss_mask_ce"]-b["loss_mask_ce"]).detach())),1.e-6)
        sum(b.values()).backward()
        self.assertTrue(all(torch.isfinite(t.grad).all() for t in pred.values()))

    def test_repeat_index(self) -> None:
        """One target matched twice must not be its own neighbour."""
        new = BoundaryCriterion(criterion(),"near",3.)
        new.loss_masks({"pred_masks":torch.randn(1,2,42,68)},[{"masks":toy()[:1]}],
                       [(torch.arange(2),torch.zeros(2,dtype=torch.long))],torch.tensor(2.))
        self.assertEqual(new.boundary_summary()["weighted_points"],0)

    def test_empty_backward(self) -> None:
        """An empty sample still has a connected zero loss."""
        pred = torch.randn(1,2,5,5,requires_grad=True)
        empty = torch.zeros(0,dtype=torch.long)
        out = BoundaryCriterion(criterion(),"all",3.).loss_masks(
            {"pred_masks":pred}, [{"masks":toy()[:0]}],[(empty,empty)],torch.tensor(1.))
        sum(out.values()).backward()
        self.assertEqual(pred.grad.abs().sum().item(),0)

