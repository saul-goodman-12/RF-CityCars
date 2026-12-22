from native_zones import zone
import numpy as np,cv2,unittest
from citycars_lab.geometry import disk
class TestBands(unittest.TestCase):
    def test_native(self):
        rng=np.random.default_rng(4)
        for u in [np.ones((27,36),np.uint8),np.zeros((27,36),np.uint8),
                  (rng.random((33,42))>.994).astype(np.uint8),np.eye(43,dtype=np.uint8)]:
            for r in [2,4,8]:
                edge,cover=zone(u,r)
                direct=cv2.dilate(u,disk(r))-cv2.erode(u,disk(r),borderType=cv2.BORDER_CONSTANT,borderValue=0)
                np.testing.assert_array_equal(edge,direct.astype(bool))
                np.testing.assert_array_equal(cover,cv2.dilate(u,disk(2*r)).astype(bool))
if __name__=='__main__':unittest.main()
