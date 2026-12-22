"""Seven-class macro AP diagnostic, keeping class effects paired by image."""
from contrasts import take
from experiment import OUT,save
from extra_plan import COCO
import csv,numpy as np
def main():
    with (OUT/'official_api_replay.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    means={}
    draws={}
    sample=np.random.default_rng(1218).integers(240,size=(1000,240))
    ids_ref=None
    for branch in ['A','Refined','CarOnly']:
        scores=[]
        simulations=[]
        for k,nm in COCO.items():
            name=nm+'_'+('Guard' if k==3 else 'A') if branch=='CarOnly' else nm+'_'+branch
            value,sims,n,ids=take(name,'mask')
            if ids_ref is None:ids_ref=ids
            assert np.array_equal(ids_ref,ids) and (n[sample].sum(1)>0).all()
            fresh=float(next(sr['native_COCO_AP'] for sr in rows if sr['cls']==nm and sr['model']==branch))
            assert abs(fresh-100*value)<1.e-9
            scores.append(fresh)
            simulations.append(100*sims)
        means[branch]=float(np.mean(scores))
        draws[branch]=np.mean(simulations,axis=0)
    diff={}
    for left,right in [('Refined','A'),('CarOnly','A'),('CarOnly','Refined')]:
        delta=draws[left]-draws[right]
        diff[left+'-'+right]=dict(estimate=means[left]-means[right],interval=np.percentile(delta,[2.5,97.5]).tolist())
    doc=dict(means=means,comparisons=diff,scope='Exploratory equal-weight macro over seven mapped foreground classes only. All categories evaluated on the same 240 frames. Same 1000 image draws across classes. Not COCO-80 or official Cityscapes AP.')
    save(OUT/'macro.json',doc)
    print(doc)
if __name__=='__main__':main()
