from car_guard import car_view
import torch,unittest
class Select(unittest.TestCase):
    def test_only_cars(self):
        lab=torch.tensor([1,8,3,3,2,0,4,6,7])
        raw=dict(labels=lab,masks=torch.zeros(9,1,2,2,dtype=torch.bool),scores=torch.ones(9))
        copy=raw['labels'].clone()
        view=car_view(raw,car_label=3)
        self.assertEqual(view['labels'].tolist(),[1,1,0,0,1,1,1,1,1])
        self.assertTrue(torch.equal(copy,raw['labels']))
        self.assertIs(view['masks'],raw['masks'])
        view['masks'][view['labels']==0]=True
        self.assertEqual(raw['masks'].sum((1,2,3)).tolist(),[0,0,4,4,0,0,0,0,0])
    def test_single_class(self):
        raw=dict(labels=torch.tensor([0,1,0]))
        self.assertEqual(car_view(raw,car_label=0)['labels'].tolist(),[0,1,0])
    def test_negative(self):
        with self.assertRaises(ValueError):car_view(dict(labels=torch.tensor([0,3])),car_label=-1)
if __name__=='__main__':unittest.main()
