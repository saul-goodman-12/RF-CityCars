"""CPU-only checks of the independent replay encoder, including empty and edge-touching masks."""
from design import REC,LOCAL,read,sha,save,HERE
from dataset import get
from replay_pair import labels,serialize,mu,torch,np
def main():
    images,anns=labels(read(REC/'protocol.json')['new']['files'])
    ref=get(LOCAL/'gt_fresh.json.gz')
    assert [j['file_name'] for j in images]==[j['file_name'] for j in ref['images']]
    for x,y in zip(anns,ref['annotations'],strict=True):
        for k in ('id','image_id','area','bbox','category_id','iscrowd'):assert x[k]==y[k],k
        assert x['segmentation']['counts'].decode('ascii')==y['segmentation']['counts']
    cases=14
    raw=dict(masks=torch.zeros((cases,1,1024,2048),dtype=torch.bool),scores=torch.linspace(.99,.1,cases),labels=torch.zeros(cases,dtype=torch.long))
    raw['masks'][1,0,12:56,17:35]=True
    raw['masks'][2,0,:,:]=True
    raw['masks'][3,0,-1,-1]=True
    raw['masks'][4,0,0,0]=True
    raw['masks'][11,0,6:9,7:13]=True
    raw['masks'][13,0,101:167,34:235]=True
    raw['labels'][12]=1
    out=[]
    serialize(raw,1,out)
    assert len(out)==13
    for i,x in zip([j for j in range(cases) if j!=12],out,strict=True):
        assert np.array_equal(mu.decode(x['segmentation']),raw['masks'][i,0].numpy())
        assert x['score']==float(raw['scores'][i])
    print(len(images),len(anns),len(out),'full-mask encoder and archive checks passed')
    save(REC/'encoding_check.json',dict(ground_truth_matches=len(anns),images=len(images),synthetic_masks=len(out),script=sha(HERE/'check_encoding.py'),replay=sha(HERE/'replay_pair.py')))
if __name__=='__main__':main()
