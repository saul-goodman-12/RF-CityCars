"""Pair diagnostics must not count duplicate predictions or reward missed cars."""
import unittest

import numpy as np
from pycocotools import mask as mu

from .encoding import pack_mask
from .pair_metrics import calculate, summarize


def mask(x: int) -> dict:
    """Native 384 fixture with a rectangular car."""
    a = np.zeros((384,384),np.uint8)
    a[150:205,x:x+68] = 1
    r,b = pack_mask(a)
    return {"segmentation":r,"inner_strip":b,"bbox":mu.toBbox(r).tolist(),
            "image_id":10,"score":.7,"iscrowd":0,"category_id":1}


class PairMetricsTest(unittest.TestCase):
    """Synthetic near pairs with one common match and one miss."""

    def test_common_support(self) -> None:
        boxes=[mask(30),mask(100),mask(170)]
        gt={"annotations":[{**b,"id":i+60} for i,b in enumerate(boxes)]}
        sets=[{"image_id":10,"pairs":[[60,61],[61,62]],"cars":3}]
        preds={"B":boxes, "C":[boxes[0],mask(101)], "D":[boxes[0],boxes[1],boxes[1]]}
        rows=calculate(gt,preds,sets)
        stats=summarize(rows,draws=8)
        self.assertEqual(len(rows),2)
        self.assertEqual(stats["common_BCD"],1)
        self.assertEqual(stats["models"]["B"]["both"],2)
        self.assertEqual(stats["models"]["D"]["both"],1)
        self.assertEqual(stats["models"]["D"]["recall"],.5)
        self.assertEqual(stats["models"]["D"]["common_error"],0.)
        self.assertGreater(stats["models"]["C"]["common_error"],0)
        self.assertLess(stats["error_delta"]["D-C"]["estimate"],0)
        self.assertEqual(stats["recall_delta"]["D-B"]["interval"],[-.5,-.5])

    def test_mismatch(self) -> None:
        gt={"annotations":[{**mask(x),"id":k+1} for k,x in enumerate((40,250))]}
        with self.assertRaises(ValueError):
            calculate(gt,{"B":[]},[{"image_id":10,"pairs":[[1,2]],"cars":2}])

    def test_no_common_pairs(self) -> None:
        gt={"annotations":[{**mask(x),"id":k+1} for k,x in enumerate((40,110))]}
        groups=[{"image_id":10,"pairs":[[1,2]],"cars":2}]
        rows=calculate(gt,{"B":[],"C":[],"D":[]},groups)
        stats=summarize(rows,draws=3)
        self.assertEqual(stats["models"]["B"]["neither"],1)
        self.assertEqual(stats["common_BCD"],0)
        self.assertIsNone(stats["models"]["D"]["common_error"])
        self.assertEqual(stats["error_delta"],{})

