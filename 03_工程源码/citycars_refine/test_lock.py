# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Holdout safety checks and development-only model selection."""
import hashlib
import unittest

from .lock import require_membership, select


def report(near: float, near_mask: float) -> dict:
    """Identical controls, variable intervention quality."""
    return {"B": (6., 36.), "Shape": (6.1, 36.1), "RGB": (10., 39.), "Rival": (near, near_mask)}


class TestSelection(unittest.TestCase):
    """No cherry-picking the best training seed or changing the primary metric."""

    def test_one_seed_outlier(self) -> None:
        """One unusual win cannot pick a new head for the experiment."""
        self.assertEqual(select([report(17., 40.), report(9.8, 39.), report(9.9, 39.)]), "RGB")

    def test_consistent_improvement(self) -> None:
        """The neighbour branch earns inclusion if it improves both means with repeated boundary wins."""
        self.assertEqual(select([report(11., 40.), report(10.2, 39.), report(10., 39.)]), "Rival")

    def test_general_regression(self) -> None:
        """No claim that a local gain alone compensates for an overall degradation."""
        self.assertEqual(select([report(12., 38.)]*3), "RGB")

    def test_halt_if_no_candidate(self) -> None:
        """An unsuccessful pilot is not authorized to advance to a confirmatory score."""
        record = report(5., 35.)
        record["RGB"] = (5., 35.)
        with self.assertRaises(ValueError):
            select([record]*3)


class TestMembership(unittest.TestCase):
    """Reject missing images, data reuse and ordering changes."""

    def setUp(self) -> None:
        self.ordered = [f"im_{i}.png" for i in range(500)]
        self.prior = self.ordered[:200]
        self.digest = hashlib.sha256("\n".join(self.ordered[200:]).encode()).hexdigest()

    def test_nominal(self) -> None:
        """The exact remaining names in preselected order are accepted."""
        self.assertEqual(require_membership(self.ordered, self.prior, self.digest), self.ordered[200:])

    def test_changed_first_block(self) -> None:
        """Any inconsistency with the first experiment is an error."""
        with self.assertRaises(ValueError):
            require_membership(self.ordered, self.prior[::-1], self.digest)

    def test_reordered(self) -> None:
        """Changing the remaining 300 keys is also invalid."""
        with self.assertRaises(ValueError):
            require_membership(self.prior + self.ordered[:199:-1], self.prior, self.digest)

    def test_duplicate(self) -> None:
        """Even a freshly supplied digest must not permit duplicate frames."""
        self.ordered[203] = self.ordered[0]
        digest = hashlib.sha256("\n".join(self.ordered[200:]).encode()).hexdigest()
        with self.assertRaises(ValueError):
            require_membership(self.ordered, self.prior, digest)
