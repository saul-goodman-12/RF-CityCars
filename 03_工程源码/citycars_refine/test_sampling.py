# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Sampling invariants and loss-level regression tests."""
import unittest

import torch
from torch import Tensor

from citycars_lab.boundary import BoundaryCriterion
from citycars_lab.test_boundary import criterion, toy
from .sampling import TopUpCriterion, replenish


class TestSupport(unittest.TestCase):
    """Test nearest-neighbour pixel identity separately from logits."""

    def setUp(self) -> None:
        """Create a row with one existing hit, repeated in the protected prefix."""
        self.xy = torch.full((3, 24, 2), 0.025)
        self.near = torch.zeros((3, 20, 20), dtype=torch.bool)
        self.near[1, 12, 15] = True
        self.near[2, 10, 10:16] = True
        self.xy[2, 0:3] = 0.525
        self.xy[2, -1] = 0.525

    def test_exact_distinct_coverage(self) -> None:
        """Repeated original points have only one vote for a quota."""
        new = replenish(self.xy, self.near)
        change = (new != self.xy).any(-1)
        self.assertEqual(change.sum(1).tolist(), [0, 1, 3])
        self.assertTrue(torch.equal(new[:, :18], self.xy[:, :18]))
        self.assertTrue(torch.equal(new[2, -1], self.xy[2, -1]))
        self.assertEqual(new[1, -1].tolist(), torch.tensor([.775, .625]).tolist())
        pixels = (new[2] * 20).floor().long()
        hit = pixels[self.near[2, pixels[:, 1], pixels[:, 0]]]
        self.assertEqual(len(torch.unique(hit, dim=0)), 4)
        self.assertTrue(torch.equal(new, replenish(new, self.near)))

    def test_no_global_random_draws(self) -> None:
        """The data loader and upstream masks retain their random number streams."""
        state = torch.random.get_rng_state()
        x = replenish(self.xy, self.near, seed=515)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(x, replenish(self.xy, self.near, seed=515)))

    def test_small_slot_budget(self) -> None:
        """One slot can supply at most one extra point even when the request is larger."""
        x = self.xy[:, :4]
        new = replenish(x, self.near)
        self.assertEqual((x != new).any(-1).sum(1).tolist(), [0, 1, 1])

    def test_empty_and_disabled(self) -> None:
        """Do nothing if quota or number of matches is zero."""
        self.assertTrue(torch.equal(replenish(self.xy, self.near, 0), self.xy))
        self.assertEqual(replenish(self.xy[:0], self.near[:0]).shape, (0, 24, 2))

    def test_reject_invalid(self) -> None:
        """Quota is a non-negative number of pixels."""
        with self.assertRaises(ValueError):
            replenish(self.xy, self.near, -1)


def dense_result(loss, masks: Tensor) -> tuple[dict, Tensor, Tensor]:
    """Fix all matched slots, including one isolated vehicle in the middle row."""
    torch.manual_seed(9)
    ids = [(torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0]))]
    losses = loss.loss_masks({"pred_masks": masks}, [{"masks": toy()}], ids, torch.tensor(3.))
    grad = torch.autograd.grad(sum(losses.values()), masks)[0]
    return losses, grad, torch.random.get_rng_state()


class TestSamplingLoss(unittest.TestCase):
    """Verify control-path gradients and BCE-only changes."""

    def test_disabled_exact_d(self) -> None:
        """Ablating quota reproduces D, including gradients."""
        p = torch.randn(1, 3, 10, 16, requires_grad=True)
        # The first backward through upstream scripted Dice can differ from its warmed-up self by one ULP.
        dense_result(BoundaryCriterion(criterion(), "near"), p)
        a = dense_result(BoundaryCriterion(criterion(), "near"), p)
        b = dense_result(TopUpCriterion(criterion(), quota=0), p)
        for k in a[0]:
            self.assertTrue(torch.equal(a[0][k], b[0][k]))
        self.assertTrue(torch.equal(a[1], b[1]))
        self.assertTrue(torch.equal(a[2], b[2]))

    def test_only_targeted_bce_changes(self) -> None:
        """BCE and its gradients change on nearby cars but not the unrelated car."""
        p = torch.linspace(-2, 2, 480).reshape(1, 3, 10, 16).requires_grad_()
        a = dense_result(BoundaryCriterion(criterion(), "near"), p)
        loss = TopUpCriterion(criterion(), quota=8, seed=13)
        b = dense_result(loss, p)
        self.assertTrue(torch.equal(a[0]["loss_mask_dice"], b[0]["loss_mask_dice"]))
        self.assertTrue(torch.equal(a[2], b[2]))
        self.assertTrue(torch.equal(a[1][0, 1], b[1][0, 1]))
        self.assertFalse(torch.equal(a[1], b[1]))
        self.assertFalse(torch.equal(a[0]["loss_mask_ce"], b[0]["loss_mask_ce"]))
        row = loss.boundary_summary()
        self.assertEqual(row["eligible"], 2)
        self.assertEqual(row["zero_after"], 0)
        self.assertEqual(row["sampled_points"], 240)
        self.assertGreater(row["extra"], 0)
        self.assertEqual(loss.boundary_summary()["extra"], 0)
