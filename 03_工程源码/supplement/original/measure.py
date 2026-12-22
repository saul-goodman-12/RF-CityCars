"""Exploratory timing study, independent of AP selection. Two trained states, four pipelines each."""
from design import REC,HERE,OUT,read,save,table,csvread,sha,check
from inputs import mapping,collect
from panels import image_id,images
from dataset import Source
from pathlib import Path
import time,sys,numpy as np
KEYS=mapping('T384')+mapping('T672')
N=32
R=len(KEYS)
def design():
    check()
    return dict(n=N,repetitions=R,keys=KEYS,panel='fresh',inputs=images('fresh')[:N],
         method='Secondary descriptive timing. First 32 new images in the fixed list. B=1. Per frame use eight runs per method, Latin rotations over eight methods. Warm up each method 3 times first. Decoded RGB to full-size device masks with CUDA sync, including preprocessing and optional refinement, excluding disk, model load, COCO serialization, and evaluation. Both backbones and refiner resident. Timings do not select a model.',
         protocol=sha(REC/'protocol.json'),script=sha(Path(__file__)),inference=sha(HERE/'infer.py'))
def freeze():
    d=design()
    f=REC/'timing_plan.json'
    if not f.exists():save(f,d)
    assert read(f)==d
    return d
def aggregate():
    data=csvread(REC/'timings.csv')
    assert len(data)==N*R*len(KEYS)
    times={}
    output=[]
    for key in KEYS:
        rows=[r for r in data if r['method']==key]
        by_frame=[]
        for i in range(N):
            g=sorted([r for r in rows if int(r['slot'])==i],key=lambda r:int(r['rep']))
            assert sorted(int(r['position']) for r in g)==list(range(R))
            assert [int(r['rep']) for r in g]==list(range(R))
            assert len({r['crops'] for r in g})==1
            by_frame.append([float(r['ms']) for r in g])
        t=np.array(by_frame)
        assert np.isfinite(t).all() and t.min()>0
        times[key]=np.median(t,axis=1)
        output.append(dict(method=key,n=t.size,median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),
             mean_ms=float(np.mean(t)),mean_crops=float(np.mean([int(r['crops']) for r in rows])),
             peak_with_both_and_head_MiB=max(float(r['peak_MiB']) for r in rows)))
    table(REC/'timing_summary.csv',output)
    deltas=[]
    for a,b in [('T672_672','T384_672'),('T672_864','T384_864'),('T672_672R','T672_672'),('T384_672R','T384_672'),
                ('T672_864','T672_672R'),('T384_864','T384_672R'),('T384_672','T384_384'),('T672_672','T672_384')]:
        diff=times[a]-times[b]
        samples=np.random.default_rng(1218).integers(0,N,size=(1000,N))
        lo,hi=np.percentile(np.median(diff[samples],axis=1),[2.5,97.5])
        deltas.append(dict(candidate=a,reference=b,paired_median_ms=float(np.median(diff)),low=float(lo),high=float(hi)))
    table(REC/'timing_delta.csv',deltas)
    meta=dict(plan=sha(REC/'timing_plan.json'),times=sha(REC/'timings.csv'),summary=sha(REC/'timing_summary.csv'),
              difference=sha(REC/'timing_delta.csv'),stats=output,paired=deltas)
    save(REC/'timing_report.json',meta)
    print('Median ms',[(r['method'],round(r['median_ms'],2)) for r in output],flush=True)
def run():
    from infer import setup,use,Detector,adjust_rgb,torch,model_digest
    d=freeze()
    paths,info=collect()
    with torch.inference_mode():
        first,head,trans=setup()
        models={'T384':first,'T672':Detector('B42')}
        check_expected={}
        for k,v in models.items():
            assert use(v,k,paths[k])==read(REC/f'forward_{k}.json')['model']
            check_expected[k]=csvread(REC/f'detect_{k}_fresh.csv')
        def once(key,photo):
            source,side=key.split('_')
            model=models[source]
            model.transform=trans[int(side.rstrip('R'))]
            refined=side.endswith('R')
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin=time.perf_counter()
            out=model.raw(photo)
            count=adjust_rgb(out,np.asarray(photo),head,'rgb') if refined else 0
            torch.cuda.synchronize()
            ms=(time.perf_counter()-begin)*1000
            peak=torch.cuda.max_memory_allocated()/2**20
            m=int((out['labels']==0).sum())
            del out
            return ms,peak,count,m
        rows=[]
        with Source() as files:
            warm=files.image(images('prior')[0])
            for key in KEYS:
                for _ in range(3):once(key,warm)
            for base in range(0,N,8):
                selected=range(base,base+8)
                photos={i:files.image(d['inputs'][i]) for i in selected}
                for rep in range(R):
                    for i,photo in photos.items():
                        start=(i+rep)%R
                        sequence=KEYS[start:]+KEYS[:start]
                        if i%2:sequence=sequence[::-1]
                        for pos,key in enumerate(sequence):
                            ms,peak,n,m=once(key,photo)
                            expected=check_expected[key.split('_')[0]][i]
                            assert m==int(expected[key])
                            assert n==(int(expected['refined']) if key.endswith('R') else 0)
                            rows.append(dict(method=key,slot=i,frame=image_id('fresh',i),rep=rep,position=pos,crops=n,
                                              detections=m,ms=ms,peak_MiB=peak))
                print('timed',base+8,'frames',flush=True)
        for k,v in models.items():assert model_digest(v.module.model)==read(REC/f'forward_{k}.json')['model']
        table(REC/'timings.csv',rows)
    aggregate()
if __name__=='__main__':
    if '--plan' in sys.argv:print(freeze()['method'])
    elif '--aggregate' in sys.argv:aggregate()
    else:run()
