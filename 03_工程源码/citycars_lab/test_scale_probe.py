"""Check resolution-only diagnostics independently of trained predictions."""
import unittest

import numpy as np

from .scale_probe import compare, reconstruct


class ScaleProbeTest(unittest.TestCase):
    """Exact resampling of uniform masks, a lost tiny car and offset contours."""

    def test_identity(self) -> None:
        a=np.zeros((100,100),np.uint8)
        a[10:60,20:60]=1
        m,b=compare(a,reconstruct(a,100))
        self.assertEqual(m,1)
        self.assertEqual(b,1)

    def test_tiny(self) -> None:
        a=np.zeros((200,300),np.uint8)
        a[10:12,20:24]=1
        approx=reconstruct(a,32)
        self.assertEqual(approx.sum(),0)
        self.assertEqual(compare(a,approx),(0,0))

    def test_offset(self) -> None:
        a=np.zeros((300,600),np.uint8)
        a[20:180,20:250]=1
        m,b=compare(a,np.roll(a,(5,5),axis=(0,1)))
        self.assertGreater(m,.85)
        self.assertLess(b,.05)

