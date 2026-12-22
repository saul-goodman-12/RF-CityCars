"""Deterministic visual sampling: ensure the gallery cannot silently cherry-pick wins."""
import unittest

import numpy as np

from .examples import crop_window, choose_examples, annuli


def point(i: int, error: float, pixels: int=60, common: bool=True) -> dict:
    """D-C error contrast."""
    return {"image_id":i,"gt":[2*i,2*i+1],"pixels":pixels,"common":common,
            "arms":{"C":{"error":.5},"D":{"error":.5+error}}}


class ViewTest(unittest.TestCase):
    """Test both directions and an uninformative fixture."""

    def test_both(self) -> None:
        rows=[point(1,-.04),point(2,.12),point(3,.03),point(4,-.1),
              point(5,-.4,2),point(6,-.3,common=False)]
        result=choose_examples(rows)
        self.assertEqual(result["lower"]["image_id"],4)
        self.assertEqual(result["higher"]["image_id"],2)

    def test_no_invention(self) -> None:
        ex=choose_examples([point(10,.12)])
        self.assertNotIn("lower",ex)
        self.assertEqual(ex["higher"]["image_id"],10)
        self.assertEqual(choose_examples([point(1,0.0,common=False)]),{})

    def test_view_edges(self) -> None:
        for bb in ([0,0,100,100],[1850,850,180,140],[680,474,7,4],[400,0,1600,1024]):
            x,y,w,h=crop_window(bb)
            self.assertTrue(0<=x<=bb[0] and 0<=y<=bb[1] and x+w<=2048 and y+h<=1024)
            self.assertGreaterEqual(x+w,bb[0]+bb[2])
            self.assertGreaterEqual(y+h,bb[1]+bb[3])

    def test_bands(self) -> None:
        a=np.zeros((3,384,384),dtype=np.uint8)
        a[0,50:90,20:50]=1
        a[1,55:90,52:90]=1
        a[2,30:50,110:150]=1
        rings,contact=annuli(a)
        self.assertTrue(np.all(contact<=rings))
        self.assertTrue(contact[0].any())
        self.assertFalse(contact[2].any())

