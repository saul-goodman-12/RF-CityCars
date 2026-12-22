from experiment import verify
from filters import guided
import unittest,numpy as np
from pixels import match
from citycars_lab.encoding import pack_mask
from pycocotools import mask as mu
def mean(x):return x.mean(axis=(2,3))
def box(x,r):
    padded=np.pad(x,r,mode='reflect')
    return mean(np.lib.stride_tricks.sliding_window_view(padded,(2*r+1,2*r+1)))
class Control(unittest.TestCase):
    def test_uniform_guide(self):
        z=np.zeros((9,13),np.float32)
        v=z.copy()
        v[:4,1:6]=1
        np.testing.assert_allclose(guided(z,v,2),box(box(v,2),2),rtol=1e-5,atol=1.e-6)
    def test_constant_signal(self):
        g=np.random.default_rng(17).random((23,13)).astype(np.float32)
        np.testing.assert_allclose(guided(g,g*0+.3),np.full_like(g,.3),rtol=1e-5,atol=1e-6)
    def test_direct_formula(self):
        rng=np.random.default_rng(1218)
        guide=rng.random((17,16)).astype(np.float32)
        v=(rng.random(guide.shape)>.4).astype(np.float32)
        a=(box(guide*v,2)-box(guide,2)*box(v,2))/(box(guide*guide,2)-box(guide,2)**2+.01)
        b=box(v,2)-a*box(guide,2)
        np.testing.assert_allclose(guided(guide,v,2),box(a,2)*guide+box(b,2),atol=2e-6)
    def test_match(self):
        obj=[dict(bbox=[10,10,8,8]),dict(bbox=[0,0,5,5])]
        pr=[dict(score=.39,bbox=[0,0,5,5]),dict(score=.4,bbox=[10,10,4,8]),dict(score=.8,bbox=[1,1,1,1])]
        self.assertEqual(match(obj,pr),{0:1})
        self.assertEqual(match(obj,pr,.39),{0:1,1:0})
        self.assertEqual(match([],pr),{})
    def test_rle(self):
        for a in [np.zeros((1024,2048),np.uint8),np.ones((1024,2048),np.uint8)]:
            for v in [0,1]:
                a[0,0]=v
                a[-1,-1]=v
                enc,_=pack_mask(a)
                np.testing.assert_array_equal(mu.decode(enc),a)
if __name__=='__main__':unittest.main()
