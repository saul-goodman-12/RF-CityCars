"""Paired frame-level runtime contrasts. All comparisons are descriptive engineering checks."""
from experiment import OUT,read,sha,save,table,verify
from extra_plan import TIMING,confirm
import csv,numpy as np
def main():
    verify()
    meta=read(OUT/'timing_meta.json')
    assert meta['protocol_detail']==confirm()['schedule'] and meta['table_sha']==sha(OUT/'timing.csv')
    with (OUT/'timing.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    ids=sorted({int(r['frame']) for r in rows})
    assert ids==list(range(7001,7033)) and len(rows)==2048
    frame_times={}
    results=[]
    out=[]
    for method in TIMING:
        items=[row for row in rows if row['method']==method]
        assert len(items)==256
        by_image=[]
        counts=[]
        for i in ids:
            samples=sorted([r for r in items if int(r['frame'])==i],key=lambda x:int(x['repetition']))
            assert sorted(int(r['position']) for r in samples)==list(range(1,9))
            assert [int(r['repetition']) for r in samples]==list(range(1,9))
            assert len({r['count'] for r in samples})==1
            vector=[float(r['ms']) for r in samples]
            by_image.append(vector)
            counts.append(int(samples[0]['count']))
            out.append(dict(frame=i,method=method,count=counts[-1],median_ms=float(np.median(vector)),min_ms=min(vector),max_ms=max(vector)))
        m=np.array(by_image)
        assert m.shape==(32,8)
        frame_times[method]=np.median(m,axis=1)
        peak=max(float(r['peak_MiB']) for r in items)
        results.append(dict(method=method,frames=32,reps=8,observations=m.size,median_ms=float(np.median(m)),p95_ms=float(np.percentile(m,95)),
             mean_ms=float(m.mean()),allocated_peak_MiB=peak,mean_crops=float(np.mean(counts)),max_crops=max(counts),
             by_round_min_ms=float(np.median(m,axis=0).min()),by_round_max_ms=float(np.median(m,axis=0).max())))
    table(OUT/'time_summary.csv',results)
    table(OUT/'time_by_frame.csv',out)
    pairs=[]
    for candidate,ref in [('RGB384','B384'),('Gate384','RGB384'),('Guided384','B384'),('B672','RGB384'),
                          ('RGB672','B672'),('Gate672','RGB672'),('B864','RGB672'),('B864','RGB384')]:
        diff=frame_times[candidate]-frame_times[ref]
        rng=np.random.default_rng(1218)
        vals=np.median(diff[rng.integers(32,size=(1000,32))],axis=1)
        lo,hi=np.percentile(vals,[2.5,97.5])
        pairs.append(dict(candidate=candidate,reference=ref,median_of_paired_differences=float(np.median(diff)),lo=float(lo),hi=float(hi),
                          faster=int((diff<0).sum()),slower=int((diff>0).sum())))
    table(OUT/'time_comparisons.csv',pairs)
    save(OUT/'time_analysis.json',dict(timing=results,paired=pairs,note='Per-method median and P95 pool 256 synchronized timings. Paired analysis takes one median of 8 repetitions per frame and method, then median of 32 differences. Bootstrap draws whole frames. GPU memory is peak PyTorch-allocated MiB, both models resident.'))
    print('Time',[(d['method'],round(d['median_ms'],2),round(d['p95_ms'],2)) for d in results])
if __name__=='__main__':main()
