"""Round-trip and geometry tests against independent native-size references."""
import unittest

import cv2
import numpy as np
from pycocotools import mask as mu

from .encoding import pack_mask, pack_image
from .geometry import boundary


class TestEncoding(unittest.TestCase):
    """Require exact bytes for RLE and exact pixel equality for the strip."""

    def check(self, a: np.ndarray) -> None:
        """Compare with the ordinary full-image pycocotools encoder."""
        r, b = pack_mask(a)
        self.assertEqual(r["size"],list(a.shape))
        self.assertIsInstance(r["counts"], str)
        expected = mu.encode(np.asfortranarray(a))
        self.assertEqual(r["counts"].encode("ascii"), expected["counts"])
        np.testing.assert_array_equal(mu.decode(r),a)
        np.testing.assert_array_equal(mu.decode(b),boundary(a))

    def test_black_white_and_seeded_noise(self) -> None:
        """Constant, alternating, thin and irregular masks, including 1D cases."""
        rng = np.random.default_rng(801)
        for size in ((1,1),(1,33),(22,1),(16,9),(25,22),(45,96)):
            for a in (np.zeros(size,np.uint8),np.ones(size,np.uint8),
                      rng.integers(2,size=size,dtype=np.uint8),rng.binomial(1,.1,size).astype(np.uint8)):
                self.check(a)

    def test_crop_edges(self) -> None:
        """Touch each edge of the native image. Holes must remain holes."""
        for x,y in ((0,0),(1948,921),(240,960),(1300,440),(0,520)):
            a = np.zeros((1024,2048),np.uint8)
            cv2.rectangle(a,(x,y),(x+99,y+124),1,-1)
            cv2.rectangle(a,(x+19,y+7),(x+38,y+90),0,-1)
            self.check(a)

    def test_car_map(self) -> None:
        """AP does not impose a score cut. Class filter precedes serialization."""
        masks = np.ones((3,6,8),dtype=np.uint8)
        rows = pack_image(10,3,np.array([3,0,3]),np.array([.73,.71,.02]),
                          np.array([[0,1,6,5],[2,1,5,3],[1,0,3,5]]),masks)
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["bbox"],[0,1,6,4])
        self.assertEqual([r["category_id"] for r in rows], [1,1])
        self.assertEqual(rows[-1]["score"], .02)
        self.assertEqual(rows[-1]["image_id"],10)
        self.assertEqual(len(pack_image(10,7,np.array([3]),np.array([.73]),np.zeros((1,4)),masks[:1])),0)

    def test_bad_geometry(self) -> None:
        """Reject malformed results, including corrupted or soft masks."""
        with self.assertRaises(ValueError):
            pack_mask(np.full((2,2),2,dtype=np.uint8))
        with self.assertRaises(ValueError):
            pack_image(10,3,np.array([3]),np.array([np.nan]),np.ones((1,4)),np.zeros((1,32,16)))

