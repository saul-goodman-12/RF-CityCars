"""Check postprocessing, class filtering and native geometry on small tensors."""
import unittest

import torch

from .predict import serialize


class SerializeTest(unittest.TestCase):
    """Preserve low scores, class order and image IDs without premature filtering."""

    def setUp(self) -> None:
        self.p={"scores":torch.tensor([.9,.7,.04],dtype=torch.bfloat16),
                "masks":torch.ones(3,1,10,13,dtype=torch.bool),
                "boxes":torch.tensor([[1,2,6,4],[0,0,13,10],[1,3,4,9]]),
                "labels":torch.tensor([3,0,3])}

    def test_top(self) -> None:
        a=serialize(self.p,10,3,(10,13))
        z=serialize(self.p,10,0,(10,13))
        self.assertEqual(len(a),2)
        self.assertEqual(len(z),1)
        self.assertLess(a[1]["score"],.05)
        self.assertEqual(a[1]["segmentation"]["size"],[10,13])
        self.assertEqual(z[0]["bbox"],[0,0,13,10])

    def test_empty(self) -> None:
        self.assertEqual(serialize(self.p,10,77,(10,13)),[])

    def test_resolution(self) -> None:
        with self.assertRaises(ValueError):
            serialize(self.p,10,0,(13,10))

