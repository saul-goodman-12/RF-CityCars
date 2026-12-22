"""Exploratory second timing block motivated by differing latencies on defense160 vs first 32.
Fixed remainder of the same 240-image list. Four methods repeated in balanced order, one per frame.
Stratify by the number of B384 crops prior to timing (not an oracle deployment rule).
"""
from experiment import HERE,OUT,CACHE,read,save,table,sha
from dataset import Source,get,iid
from pathlib import Path
from deploy import setup,launch,transform,application,path
import torch,cv2,time,statistics,math
import numpy as np
methods=['B384','Gate384','RGB384','B672']
bands=[(0,7),(8,15),(16,23),(24,999)]
def plan():
    return dict(methods=methods,frames=208,indices=[32,239],rounds=4,bands=[list(t) for t in bands],
        plan=sha(OUT/'plan.json'),code=sha(Path(__file__)),deployment=sha(HERE/'deploy.py'),
        initial=sha(OUT/'timing.csv'),previous=sha(OUT/'time_comparisons.csv'),
        purpose='Follow-up after looking at initial 32 and previously used 160. Held back from primary timing only. No tuning. 4 methods x remaining 208 frames x 4 same-frame Latin rotations. Within-frame median RGB384 minus B672. Condition on n RGB384 regions, not on GT count. Timing differences are descriptive, not different accuracy results. Batch=1. Time from decoded PIL to device masks, CUDA synchronized.')
@torch.inference_mode()
def run():
    info=launch()
    planfile=OUT/'cost_followup_plan.json'
    if not planfile.exists():save(planfile,plan())
    assert read(planfile)==plan()
    det,head,ident=setup()
    assert ident=='RGB42'
    pre={k:transform(int(k[-3:])) for k in methods}
    meta=read(OUT/'detector_meta.json')
    assert meta['weights']==det.digest
    def once(pic,k):
        det.transform=pre[k]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        raw=det.raw(pic)
        count=application(raw,pic,head,k)
        torch.cuda.synchronize()
        ms=(time.perf_counter()-started)*1000
        peak=torch.cuda.max_memory_allocated()/2**20
        del raw
        return count,ms,peak
    rows=[]
    with Source() as stream:
        warm=stream.image(info['files'][0])
        for k in methods:
            for _ in range(3):once(warm,k)
        # Small frame blocks cap host RAM. Image decoding is never part of a timing.
        for start in range(32,240,16):
            idx=list(range(start,start+16))
            imgs={i:stream.image(info['files'][i]) for i in idx}
            expected={i:get(path('base',i))['counts'] for i in idx}
            for r in range(4):
                for i in idx:
                    j=(i+r)%4
                    order=methods[j:]+methods[:j]
                    if i%2:order=order[::-1]
                    for position,k in enumerate(order):
                        n,ms,peak=once(imgs[i],k)
                        assert n==expected[i][k]
                        rows.append(dict(frame=iid(i),method=k,repeat=r+1,position=position+1,count=n,ms=ms,peak_MiB=peak))
            print('checked frames',start-16,'of 208',flush=True)
    assert len(rows)==208*16
    table(OUT/'cost_followup.csv',rows)
    sample=[]
    for i in range(32,240):
        record=dict(frame=iid(i))
        for k in methods:
            runset=[v for v in rows if v['frame']==iid(i) and v['method']==k]
            assert sorted(i['position'] for i in runset)==[1,2,3,4]
            assert len(set(v['count'] for v in runset))==1
            record[k]=statistics.median(v['ms'] for v in runset)
            if k in ('RGB384','Gate384'):record[k+'_count']=runset[0]['count']
        sample.append(dict(**record,extra=record['RGB384']-record['B384'],contrast=record['RGB384']-record['B672']))
    table(OUT/'cost_by_frame.csv',sample)
    def describe(items):
        if not items:return dict(n=0)
        t=np.asarray([[r[k] for k in methods+['extra','contrast']] for r in items])
        d=t[:,-1]
        draw=np.random.default_rng(1218).integers(len(items),size=(1000,len(items)))
        return dict(n=len(items),median=dict(zip(methods+['extra','contrast'],np.median(t,axis=0).tolist())),
                 rgb_faster=int((d<0).sum()),b672_faster=int((d>0).sum()),
                 interval=np.percentile(np.median(d[draw],axis=1),[2.5,97.5]).tolist())
    scores={str(a):describe([r for r in sample if a<=r['RGB384_count']<=b]) for a,b in bands}
    one=describe(sample)
    assert sum(v['n'] for v in scores.values())==one['n']==208
    times={k:np.percentile([r['ms'] for r in rows if r['method']==k],[50,95]).tolist() for k in methods}
    save(OUT/'cost_followup.json',dict(plan=sha(planfile),raw=sha(OUT/'cost_followup.csv'),by_frame=sha(OUT/'cost_by_frame.csv'),
          all=one,bands=scores,pooled_median_p95=times,definition='Compare within-image median of 4 repeats. extra = RGB384 minus B384. contrast = RGB384 minus B672. Percentile intervals from 1000 paired resamples of complete images, conditional on bins. Not causal or a universal crossover.'))
    print(one,scores,times)
if __name__=='__main__':run()
