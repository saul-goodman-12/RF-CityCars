"""Unit tests for our evaluation, using deliberately tiny masks with known answers."""
import unittest
import numpy as np
from .geometry import grid384, pairs, boundary, match, cross_error


class TestGeometry(unittest.TestCase):
    """Confirm nearest-centre sampling, inner boundary and pair statistics."""

    def test_center(self) -> None:
        """Each output centre selects its containing source pixel, including exact ties."""
        m = np.arange(768, dtype=np.int32).reshape(1, 768)
        self.assertEqual(grid384(m)[0, 1], 3)
        self.assertEqual(grid384(m)[-1, -1], 767)

    def test_border(self) -> None:
        """An all-ones 6 by 6 square has a one-pixel border with 20 pixels."""
        self.assertEqual(int(boundary(np.ones((6, 6), dtype=np.uint8)).sum()), 20)

    def test_pair_definition(self) -> None:
        """Two touching vehicles are counted once, distant third is excluded."""
        a = np.zeros((3,32,64), np.uint8)
        a[0, 1:10,3:13] = 1
        a[1, 1:10,13:18] = 1
        a[2, 1:10,40:58] = 1
        self.assertEqual(list(pairs(a)), [(0,1)])

    def test_pair_different_images(self) -> None:
        """An empty image has no neighbouring pairs."""
        self.assertEqual(list(pairs(np.zeros((0,32,64), np.uint8))), [])

    def test_one_to_one(self) -> None:
        """Two GTs cannot share one matched prediction, even with a tied overlap."""
        found = match(np.array([[.5,.5],[.1,.2]]), np.array([.6,.8]))
        self.assertEqual(len(found),1)

    def test_threshold(self) -> None:
        """Low score and low IoU are rejected independently; exact thresholds are accepted."""
        self.assertEqual(match(np.array([[1.,.1],[.499,.5]]),np.array([.39,.4])), {1:1})

    def test_maximum_cardinality(self) -> None:
        """Prefer two acceptable pairs even when one strong match competes with them."""
        self.assertEqual(match(np.array([[1.,.51],[.50,.1]]),np.ones(2)),{0:1,1:0})

    def test_error(self) -> None:
        """Two locations and two masks, one incorrect bit, yield 1/4."""
        gt = np.array([[[1,0,1]],[[0,1,0]]], dtype=bool)
        pred = gt.copy()
        pred[0,0,0] = False
        pred[0,0,2] = False
        self.assertEqual(cross_error(gt,pred,np.array([[True,True,False]])), .25)

