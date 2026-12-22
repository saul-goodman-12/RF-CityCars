"""Synthetic cases for native COCO and paired resampling, independent of the GPU."""
import unittest

import numpy as np
from pycocotools import mask as mu

from .encoding import pack_mask
from .metrics import prepare, evaluate, ap_from_images, fixed_point, bootstrap


def rectangle(x: int=15,y: int=12,w: int=60,h: int=48) -> np.ndarray:
    """A simple mask large enough that strip IoU differs sharply from region IoU."""
    m = np.zeros((80,120),np.uint8)
    m[y:y+h,x:x+w] = 1
    return m


def det(i: int, a: np.ndarray, s: float=.7) -> dict:
    """One prediction dictionary."""
    seg,b = pack_mask(a)
    return {"image_id":i,"category_id":1,"segmentation":seg,"inner_strip":b,
            "bbox":mu.toBbox(seg).tolist(),"score":s}


def ground(rows: list[tuple]) -> dict:
    """Build COCO ground truth without using evaluator internals."""
    data={"images":[{"id":i,"height":80,"width":120} for i in (1,2,3,4)],
          "categories":[{"id":1,"name":"car"}], "annotations":[]}
    for k,(iid,mask,crowd) in enumerate(rows):
        r = mu.encode(np.asfortranarray(mask))
        data["annotations"].append({"image_id":iid,"category_id":1,"id":k+1,"segmentation":r,
            "area":int(mask.sum()),"bbox":mu.toBbox(r).tolist(),"iscrowd":int(crowd)})
    return prepare(data)


class TestMetrics(unittest.TestCase):
    """Tests include no-GT images, crowd regions and duplicate detections."""

    def test_perfect(self) -> None:
        gt=ground([(1,rectangle(),0)])
        for k in ("box","mask","boundary"):
            scored, blocks = evaluate(gt,[det(1,rectangle(),.4)],k,{"all":[1,2,3,4]})
            self.assertAlmostEqual(scored["all"]["AP"],1)
            self.assertEqual(len(blocks),4)
            self.assertEqual(scored["all"]["F1"],1)
            self.assertAlmostEqual(ap_from_images(list(blocks.values())),1)

    def test_shift(self) -> None:
        gt=ground([(1,rectangle(),0)])
        pred=[det(1,rectangle(18,15))]
        region,_=evaluate(gt,pred,"mask",{"all":[1,2,3,4]})
        sensitive,_=evaluate(gt,pred,"boundary",{"all":[1,2,3,4]})
        self.assertGreater(region["all"]["AP"],.5)
        self.assertEqual(sensitive["all"]["AP"],0)

    def test_crowd_and_cutoff(self) -> None:
        gt=ground([(1,rectangle(),0),(2,rectangle(),1),(3,rectangle(),0)])
        rows=[det(1,rectangle(),.7),det(1,rectangle(),.6),det(2,rectangle(25,23,16,13),.96),
              det(3,rectangle(),.39),det(4,rectangle(),.50)]
        for k in ("mask","boundary"):
            r,blk=evaluate(gt,rows,k,{"all":[1,2,3,4],"sub":[2,3]})
            rates=fixed_point(list(blk.values()))
            self.assertEqual((rates["TP"],rates["FP"],rates["FN"]),(1,2,1))
            self.assertAlmostEqual(rates["F1"],.4)
            self.assertAlmostEqual(r["sub"]["AP"],1)
            self.assertEqual(r["sub"]["F1"],0)
            self.assertAlmostEqual(ap_from_images(list(blk.values())),r["all"]["AP"])
            self.assertAlmostEqual(ap_from_images([blk[2],blk[3]]),r["sub"]["AP"])

    def test_empty_predictions(self) -> None:
        gt=ground([(1,rectangle(),0)])
        r,blk=evaluate(gt,[],"mask",{"all":[1,2,3,4]})
        self.assertEqual(r["all"]["AP"],0)
        self.assertEqual(r["all"]["FN"],1)
        self.assertEqual(ap_from_images(list(blk.values())),0)

    def test_draw_with_no_positives(self) -> None:
        """Do not treat draws of only empty roads as AP=0. Redraw the same images for every arm."""
        gt=ground([(1,rectangle(),0)])
        _,b=evaluate(gt,[det(1,rectangle())],"mask",{"all":[1,2,3,4]})
        ci=bootstrap({"C":b, "D":b},[1,2,3,4],draws=30)
        self.assertEqual(ci["D-C"]["interval"],[0,0])
        self.assertEqual(ci["D-C"]["draws"],30)
        with self.assertRaises(ValueError):
            bootstrap({"C":b,"D":b},[2,3,4],draws=2)

    def test_paired(self) -> None:
        gt=ground([(i,rectangle(),0) for i in (1,2,3,4)])
        pred=[det(1,rectangle()),det(2,rectangle(22)),det(4,rectangle(),.3)]
        r,b=evaluate(gt,pred,"mask",{"all":[1,2,3,4]})
        self.assertAlmostEqual(ap_from_images(list(b.values())),r["all"]["AP"])
        ci=bootstrap({"C":b, "D":b},[1,2,3,4],draws=30)
        self.assertEqual(ci["D-C"]["interval"],[0,0])
        self.assertEqual(ci["D-C"]["estimate"],0)

