from experiment import inputs,render
import unittest,numpy as np,torch
from citycars_refine import head,roi
class Isolation(unittest.TestCase):
    def setUp(self):
        self.a=torch.randint(0,256,(2,6,32,32),generator=torch.Generator().manual_seed(101),dtype=torch.uint8)
    def test_equality(self):
        for arm,m in [('RGB','rgb'),('Shape','shape'),('Low','rgb')]:
            for x,y in zip(inputs(self.a,arm),head.inputs(self.a,m)):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
    def test_binary(self):
        x,b=inputs(self.a,'Binary')
        self.assertEqual(x[:,7].count_nonzero(),0)
        self.assertTrue(torch.equal(b,(self.a[:,3]>127).float()*2-1))
        raw=self.a.clone()
        raw[:,4:]=0
        for i,j in zip(inputs(raw,'Binary'),(x,b)):self.assertTrue(torch.equal(i,j))
    def test_detail(self):
        x,b=inputs(self.a,'NoDetail')
        y,c=head.inputs(self.a,'rgb')
        self.assertEqual(x[:,3:6].count_nonzero(),0)
        self.assertTrue(torch.equal(x[:,:3],y[:,:3]) and torch.equal(x[:,6:],y[:,6:]) and torch.equal(b,c))
    def test_target(self):
        a,b=inputs(self.a,'Direct')
        self.assertTrue(a[:,6].abs().max()>0 and a[:,7:].count_nonzero()==0 and a[:,3:6].count_nonzero()==0 and b.count_nonzero()==0)
        x,p=inputs(self.a,'Photo')
        self.assertTrue(torch.equal(x[:,:3],a[:,:3]) and x[:,3:].count_nonzero()==0 and p.count_nonzero()==0)
    def test_render(self):
        m=np.zeros((29,35),np.uint8)
        m[:22,:8]=1
        f=np.zeros((128,128,6),np.uint8)
        f[...,4]=128
        p=roi.Patch(0,(0,0,26,28),m,f)
        for arm in ['RGB','Low','NoDetail','Shape','Binary']:
            np.testing.assert_equal(render(p,np.zeros((128,128),np.float32),arm),m)
        np.testing.assert_equal(render(p,np.full((128,128),.9,np.float32),'Binary'),m)
        self.assertEqual(render(p,np.zeros((128,128),np.float32),'Direct').sum(),0)
        self.assertEqual(render(p,np.full((128,128),.1,np.float32),'Photo').sum(),26*28)
if __name__=='__main__': unittest.main()
