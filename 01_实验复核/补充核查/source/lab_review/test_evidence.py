"""Functional checks of scoring and the resampling units. Synthetic 240-image fixture."""
import unittest,numpy as np
from dataset import iid,truth
from citycars_lab.encoding import pack_mask
from citycars_lab.metrics import ap_from_images,evaluate
from pycocotools import mask as mu
from evaluate import pack_blocks,unpack_blocks,fixed
from contrasts import draw_indices
from experiment import verify,seq
class Evidence(unittest.TestCase):
    def setUp(self):
        z=np.zeros((18,25),np.uint8)
        z[3:15,1:16]=1
        seg,strip=pack_mask(z)
        self.obj=dict(category_id=1,image_id=iid(0),bbox=mu.toBbox(seg).tolist(),area=int(mu.area(seg)),segmentation=seg,inner_strip=strip,iscrowd=0,id=1)
        self.pr=dict(self.obj,score=.90)
        self.doc=dict(images=[dict(id=iid(i),height=18,width=25) for i in range(240)],annotations=[self.obj],categories=[dict(id=1,name='car')])
        self.g={'all':[iid(i) for i in range(240)]}
    def test_perfect(self):
        mask,blocks=evaluate(self.doc,[self.pr],'mask',self.g)
        self.assertAlmostEqual(mask['all']['AP'],1.)
        pack_blocks('fixture','mask',blocks)
        again=unpack_blocks('fixture','mask')
        self.assertAlmostEqual(ap_from_images(list(again.values())),1.)
        self.assertEqual(sum(v['n'] for v in again.values()),1)
        indices=draw_indices(list(again.values()))
        self.assertEqual(indices.shape,(1000,240))
        self.assertTrue(np.all(np.any(indices==0,axis=1)))
    def test_only_background_changed(self):
        # Same candidate, score and box, mask moved to background.
        a=np.zeros((18,25),np.uint8)
        a[1,1]=1
        seg,strip=pack_mask(a)
        other=dict(self.pr,segmentation=seg,inner_strip=strip)
        fixed([self.pr],[other])
        for k,expected in [('box',1.),('mask',0.),('boundary',0.)]:
            rec,_=evaluate(self.doc,[other],k,self.g)
            self.assertAlmostEqual(rec['all']['AP'],expected)
        with self.assertRaises(AssertionError):fixed([self.pr],[dict(self.pr,score=.9001)])
    def test_order_matters(self):
        # A false positive before a single true positive halves the precision envelope.
        false=dict(self.pr,score=.91,image_id=iid(200))
        result,blocks=evaluate(self.doc,[false,self.pr],'mask',self.g)
        self.assertAlmostEqual(result['all']['AP'],.5)
        self.assertAlmostEqual(ap_from_images([blocks[iid(0)],blocks[iid(200)],blocks[iid(200)]]),1/3)
    def test_manifest(self):
        p=verify()
        self.assertEqual(len({seq(f) for f in p['files']}),240)
        d,g=truth()
        self.assertEqual([r['file_name'] for r in d['images']],p['files'])
        self.assertEqual(len(g['adjacent']),202)
        self.assertEqual(sum(not a['iscrowd'] for a in d['annotations']),2265)
if __name__=='__main__':unittest.main()
