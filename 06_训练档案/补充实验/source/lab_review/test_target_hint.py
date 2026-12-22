import unittest
import numpy as np
from pycocotools import mask as mu
from target_hint import crop_mask,counts
def rect(x1,y1,x2,y2):
    return crop_mask((x1,y1,x2,y2),10,14)
class TestTargetHint(unittest.TestCase):
    def test_adjacent_crop(self):
        own=rect(0,3,5,7)
        other=rect(5,3,11,7)
        remote=rect(12,6,13,7)
        window=rect(1,1,8,8)
        result=counts(window,own,[other,remote],dict(both=rect(1,3,7,7),just=rect(1,3,5,7)))
        self.assertEqual((result['target'],result['in_crop'],result['other']),(20,16,12))
        self.assertEqual(result['both_other'],8)
        self.assertEqual(result['just_other'],0)
        self.assertEqual(result['both_tp'],result['just_tp'])
        self.assertAlmostEqual(result['both_iou'],16/(20+8))
        self.assertAlmostEqual(result['just_iou'],16/20)
    def test_crop_alone(self):
        own=rect(1,1,4,4)
        win=rect(0,0,6,6)
        for others in ([],[rect(6,1,8,7)]):
            result=counts(win,own,others,dict(p=own))
            self.assertEqual(result['p_iou'],1.)
            self.assertEqual(result['other'],0)
            self.assertEqual(result['p_other'],0)
    def test_outside_candidate_fails(self):
        with self.assertRaises(AssertionError):
            counts(rect(1,1,6,6),rect(1,2,4,5),[],dict(p=rect(0,0,3,3)))
if __name__=='__main__':unittest.main()
