"""Supplement to the eight single-class timings. Keep A and RGB42 resident throughout."""
from guard_demo import GuardedCOCO
from experiment import HERE,OUT,CACHE,read,table,save,verify,sha
from dataset import Source,iid
from evaluate import validated_rows
import time,torch,numpy as np
from pathlib import Path
@torch.inference_mode()
def run():
    p=verify()
    data=validated_rows('guard')
    check=read(OUT/'guard_meta.json')
    assert check['proof']['guard']==sha(HERE/'car_guard.py')
    model=GuardedCOCO(CACHE/'multi')
    assert model.info==check['frozen_detector']
    def once(pic,guard):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        raw=model.raw(pic)
        n=model.apply(raw,pic) if guard else 0
        torch.cuda.synchronize()
        ms=(time.perf_counter()-start)*1000
        peak=torch.cuda.max_memory_allocated()/2**20
        del raw
        return dict(name='CarOnly' if guard else 'A',count=n,ms=ms,peak_MiB=peak)
    with Source() as source:
        pics=[source.image(f) for f in p['files'][:32]]
    for im in pics[:5]:
        for t in (False,True):once(im,t)
    rows=[]
    for r in range(6):
        for i,im in enumerate(pics):
            a=bool((r+i)%2)
            for j,guard in enumerate((a,not a)):
                rec=once(im,guard)
                assert rec['count']==(int(data[i]['car_processed']) if guard else 0)
                rows.append(dict(frame=iid(i),repetition=r+1,position=j+1,**rec))
        print('multiclass timing',r+1,flush=True)
    table(OUT/'guard_timing.csv',rows)
    summary={}
    for key in ['A','CarOnly']:
        g=[r for r in rows if r['name']==key]
        assert len(g)==192
        by=[]
        for i in range(32):
            v=[r for r in g if r['frame']==iid(i)]
            assert sorted(r['position'] for r in v)==[1,1,1,2,2,2]
            by.append(float(np.median([r['ms'] for r in v])))
        timings=[r['ms'] for r in g]
        summary[key]=dict(median_ms=float(np.median(timings)),p95_ms=float(np.percentile(timings,95)),
                   allocated_peak_MiB=max(r['peak_MiB'] for r in g),by_image=by)
    delta=np.array(summary['CarOnly']['by_image'])-np.array(summary['A']['by_image'])
    draws=np.random.default_rng(1218).integers(32,size=(1000,32))
    summary.update(plan=sha(OUT/'plan.json'),timing_sha=sha(OUT/'guard_timing.csv'),frames=32,repeats=6,
             paired_median_ms=float(np.median(delta)),interval=np.percentile(np.median(delta[draws],axis=1),[2.5,97.5]).tolist(),
             scope='A 384 vs A 384 plus car-only refinement, batch 1. First 32 frames, 6 rounds, alternating order. Decoded PIL through native device masks. Excludes file reads, labels, scoring and display. Both models resident. Synchronized.')
    save(OUT/'guard_time_summary.json',summary)
    print('guard latency ms',summary['A']['median_ms'],summary['CarOnly']['median_ms'])
if __name__=='__main__':run()
