from locality import sectors
import unittest,numpy as np
from citycars_lab.geometry import pairs
class Geography(unittest.TestCase):
    def test_facing(self):
        a=np.zeros((3,30,45),np.uint8)
        a[0,5:25,4:14]=1
        a[1,5:25,15:25]=1
        a[2,5:25,36:43]=1
        zones=sectors(a)
        self.assertTrue(zones[0][0][13,13] and zones[1][0][13,15])
        self.assertTrue(zones[0][1][13,4] and not zones[0][0][13,4])
        self.assertFalse(zones[2][0].any())
        self.assertTrue(zones[2][1].any())
        self.assertTrue(all(not (l&r).any() for l,r in zones))
        self.assertTrue(np.array_equal(zones[0][0]|zones[1][0],pairs(a)[0,1]))
    def test_empty(self):
        self.assertEqual(sectors(np.zeros((0,60,60),np.uint8)),[])
if __name__=='__main__':unittest.main()
