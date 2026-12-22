"""Ensure the training sample order can be compared without retaining images."""
import unittest

import torch

from .trace import EpochOrder


class CheckOrder(unittest.TestCase):
    """Batch boundaries do not change the sequence of image identifiers."""

    def test_order_and_reset(self):
        trace = EpochOrder()
        a, b = ({"image_id":torch.tensor([i])} for i in (1,2))
        trace.add([a])
        trace.add([b])
        first = trace.finalize()
        self.assertEqual(first["images_seen"],2)
        self.assertEqual(first["images_unique"],2)
        trace.add([a,b])
        self.assertEqual(first,trace.finalize())
        trace.add([b,a])
        self.assertNotEqual(first["order_sha256"], trace.finalize()["order_sha256"])
        trace.add([b,b])
        self.assertEqual(trace.finalize()["images_unique"], 1)

