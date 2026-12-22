# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Sanity checks for descriptive analysis only, independent of model selection."""
from unittest import TestCase

from .groups import split_by_pairs, transitions


def scene(i,ref,cur,before=None,after=None):
    return {"image_id":i,"gt":[i,i+100],"arms":{"B":{"count":ref,"error":before},
            "RGB42":{"count":cur,"error":after}}}


class GroupsTests(TestCase):
    def test_unchanged_and_regression(self):
        s=transitions([scene(1,2,2,.2,.1),scene(2,2,2,.1,.1),scene(3,2,2,.2,.3),
                       scene(4,1,2,None,.4),scene(5,2,1,.4,None),scene(6,1,0)],"RGB42")
        self.assertEqual([s[k] for k in ("improved","unchanged","worse","gained","lost","neither_complete")],
                         [1]*6)

    def test_pair_required_for_error(self):
        with self.assertRaises(ValueError):
            transitions([scene(1,2,1,.3,.2)],"RGB42")

    def test_duplicate_record(self):
        with self.assertRaises(ValueError):
            transitions([scene(4,1,1),scene(4,0,2,None,.1)],"RGB42")

    def test_frame_order(self):
        s=split_by_pairs([{"image_id":1,"pairs":[[2,3]]},{"image_id":2,"pairs":[]}],[1,2])
        self.assertEqual(s,{"adjacent":[1],"other":[2]})
        with self.assertRaises(ValueError):
            split_by_pairs([{"image_id":1,"pairs":[[2,3]]},{"image_id":2,"pairs":[]}],[2,1])

    def test_abnormal_pair(self):
        with self.assertRaises(ValueError):
            transitions([scene(1,2,2,.1,1.1)],"RGB42")
