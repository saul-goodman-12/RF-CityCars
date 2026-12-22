# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Check the experimental ablations and optimization target."""
import unittest
import torch

from .head import Refinement, inputs, objective


class TestFeatures(unittest.TestCase):
    """Features are a function of the image and prediction only."""

    def setUp(self) -> None:
        """Raw RGB, own mask, encoded distance and maximum rival confidence."""
        self.raw = torch.randint(0, 256, (2, 6, 64, 64), generator=torch.Generator().manual_seed(14),
                                 dtype=torch.uint8)

    def test_shape_invariance(self) -> None:
        """The capacity control cannot see the RGB or other detections."""
        different = self.raw.clone()
        different[:, [0, 1, 2, 5]] = 0
        x, _ = inputs(self.raw, "shape")
        y, _ = inputs(different, "shape")
        self.assertTrue(torch.equal(x, y))

    def test_rival_only(self) -> None:
        """Remove only neighbour signal. Never change the distance prior."""
        rgb, prior = inputs(self.raw, "rgb")
        full, other = inputs(self.raw, "rival")
        self.assertFalse(torch.equal(rgb, full))
        self.assertTrue(torch.equal(rgb[:, :-1], full[:, :-1]))
        self.assertTrue(torch.equal(prior, other))
        self.assertAlmostEqual(prior[0, 0, 0].item(), (int(self.raw[0, 4, 0, 0])-128)/32)

    def test_reject_label_plane(self) -> None:
        """The seventh channel is ground truth and forbidden at prediction time."""
        with self.assertRaises(ValueError):
            inputs(torch.zeros((1, 7, 32, 32), dtype=torch.uint8), "rgb")


class TestOptimization(unittest.TestCase):
    """Gradient direction and initial output must be independent of chance."""

    def test_correct_better(self) -> None:
        """Correct foreground and background should be less costly than reversed predictions."""
        truth = torch.zeros((2, 32, 32))
        truth[:, 9:20, 8:19] = 1.
        good = (truth * 2 - 1) * 5
        self.assertLess(objective(good, truth).item(), objective(-good, truth).item())

    def test_push_errors(self) -> None:
        """One derivative sign on foreground, the opposite sign on background."""
        x = torch.zeros((1, 32, 32), requires_grad=True)
        target = torch.zeros_like(x)
        target[:, 10:20, 10:22] = 1.
        score = objective(x, target)
        score.backward()
        self.assertTrue((x.grad[target.bool()] < 0).all())
        self.assertTrue((x.grad[~target.bool()] > 0).all())

    def test_zero_then_learn(self) -> None:
        """The initialized correction is identically zero and learns from a real optimizer step."""
        raw = torch.randint(0, 256, (3, 6, 64, 64), dtype=torch.uint8)
        x, prior = inputs(raw, "rival")
        net = Refinement()
        out = net(x)
        self.assertTrue(torch.equal(out, torch.zeros_like(prior)))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        y = torch.ones_like(prior)
        loss = objective(prior + out, y)
        loss.backward()
        opt.step()
        self.assertLess(float(objective(prior + net(x), y).detach()), float(loss.detach()))
