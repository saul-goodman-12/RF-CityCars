"""Whole-image paired bootstrap of single-class COCO AP. Replicates use the same resampled frames on both sides."""
from experiment import CACHE,OUT,HERE,read,save,verify,sha,table,SEEDS,ALL
from evaluate import unpack_blocks
from extra_plan import COCO,TIMING
from citycars_lab.metrics import ap_from_images
from citycars_refine.comparisons import paired_ap
from concurrent.futures import ProcessPoolExecutor
import numpy as np,os,sys,cv2
from pathlib import Path
from collections import defaultdict
def subsets():
    return read(OUT/'truth_audit.json')['groups']
def draw_indices(blocks,draws=1000):
    support=np.array([v['n'] for v in blocks])
    if support.sum()==0:raise ValueError('no target')
    rng=np.random.default_rng(1218)
    sample=rng.integers(len(blocks),size=(draws,len(blocks)))
    missing=support[sample].sum(1)==0
    while missing.any():
        sample[missing]=rng.integers(len(blocks),size=(int(missing.sum()),len(blocks)))
        missing=support[sample].sum(1)==0
    return sample
def resample_task(job):
    name,metric=job
    scope='adjacent' if metric=='boundary' else 'all'
    ids=sorted(subsets()[scope])
    path=CACHE/'blocks'/f'{name}_{metric}.npz'
    saved=CACHE/'margins'/path.name
    saved.parent.mkdir(exist_ok=True)
    if saved.exists():
        with np.load(saved,allow_pickle=False) as z:
            if z['code'].item()==sha(Path(__file__)) and z['source'].item()==sha(path):
                return name,metric
    blocks=unpack_blocks(name,metric)
    entries=[blocks[i] for i in ids]
    draw=draw_indices(entries)
    samples=np.asarray([ap_from_images([entries[i] for i in s]) for s in draw.tolist()])
    assert len(samples)==1000 and np.isfinite(samples).all()
    np.savez_compressed(saved,code=sha(Path(__file__)),source=sha(path),obs=ap_from_images(entries),
                  n=np.asarray([e['n'] for e in entries]),samples=samples,ids=ids)
    return name,metric
def take(name,metric):
    with np.load(CACHE/'margins'/f'{name}_{metric}.npz',allow_pickle=False) as z:
        assert z['source'].item()==sha(CACHE/'blocks'/f'{name}_{metric}.npz') and z['code'].item()==sha(Path(__file__))
        return float(z['obs']),z['samples'],z['n'],z['ids']
def single(record,left,right,metric):
    a,v,s,n=take(left,metric)
    b,w,t,m=take(right,metric)
    scope='all' if metric=='mask' else 'adjacent'
    assert np.array_equal(s,t) and np.array_equal(n,m)
    for label,num in ((left,a),(right,b)):
        assert abs(record[label][metric][scope]['AP']-num)<1.e-10
    lo,hi=np.percentile((v-w)*100,[2.5,97.5])
    return dict(left=left,right=right,kind=metric,scope=scope,frames=len(n),positives=int(s.sum()),AP_left=a*100,AP_right=b*100,
                difference=(a-b)*100,lo=float(lo),hi=float(hi),draws=len(v))
def validate(x):
    m=x['kind']
    a,b=x['left'],x['right']
    blocks={name:unpack_blocks(name,m) for name in (b,a)}
    ids=subsets()[x['scope']]
    # Compare the exact registered statistic and interval to the upstream routine on 25 resamples.
    ref=paired_ap(blocks,ids,25)[a+'-'+b]
    _,v,_,_=take(a,m)
    _,w,_,_=take(b,m)
    assert abs(ref['estimate']*100-x['difference'])<1.e-8
    np.testing.assert_allclose(ref['interval'],np.percentile(v[:25]-w[:25],[2.5,97.5]),atol=1.e-10,rtol=0)
def run(kind,workers):
    results=read(OUT/(kind+'.json'))
    if kind=='deployment':
        tests=[('RGB384','B384'),('Guided384','B384'),('RGB384','Guided384'),('Gate384','RGB384'),
               ('B672','RGB384'),('RGB672','B672'),('Gate672','RGB672'),('B864','B672'),('B864','RGB672'),('B864','RGB384')]
    elif kind=='transfer':
        tests=[(n+'_Refined',n+'_A') for n in COCO.values()]
    elif kind=='ablation':
        tests=[('RGB42','Low42'),('RGB42','Shape42'),('RGB42','NoDetail42'),('RGB42','Binary42'),('RGB42','Direct42'),
              ('RGB42','Equal42'),('Direct42','Photo42'),('Low42','Shape42'),('Shape42','B384'),('Direct42','B384')]
    else:raise ValueError(kind)
    jobs=[]
    for metric in ['mask'] if kind=='transfer' else ['mask','boundary']:
        for left,right in tests:
            for name in (left,right):
                if (name,metric) not in jobs:jobs.append((name,metric))
    if kind=='ablation':
        jobs.extend([(tag+str(s),'mask') for s in SEEDS[1:] for tag in ['RGB','Low']])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job in pool.map(resample_task,jobs):print('resampled',*job,flush=True)
    rows=[single(results,a,b,metric) for a,b in tests for metric in (['mask'] if kind=='transfer' else ['mask','boundary'])]
    if kind=='ablation':
        rows.extend([single(results,'RGB'+str(s),'Low'+str(s),'mask') for s in SEEDS[1:]])
        seedrows=[]
        for arm in ALL:
            rec=dict(arm=arm)
            for m,scope in [('mask','all'),('boundary','adjacent')]:
                scores=[100*results[f'{arm}{s}'][m][scope]['AP'] for s in SEEDS]
                for seed,value in zip(SEEDS,scores):rec[f'{m}_{seed}']=value
                rec[m+'_mean']=float(np.mean(scores))
                rec[m+'_sd']=float(np.std(scores,ddof=1))
            seedrows.append(rec)
        table(OUT/'by_seed.csv',seedrows)
        city()
    validate(rows[0])
    table(OUT/(kind+'_paired.csv'),rows)
    save(OUT/(kind+'_paired.json'),dict(comparisons=rows,plan=sha(OUT/'plan.json'),seed=1218,source_sha=sha(OUT/(kind+'.json')),
        description='Paired image bootstrap. Percentile 95% interval in AP points. Conditional on trained weights. No multiplicity correction for exploratory outcomes.'))
    print(kind,rows[0],flush=True)
def city():
    # Leave-one-city-out sensitivity analyses for the main contrast only.
    files=read(OUT/'plan.json')['files']
    by_city=defaultdict(list)
    all_ids=subsets()['all']
    for f,idx in zip(files,all_ids,strict=True):by_city[f.split('_')[0]].append(idx)
    heads={k:unpack_blocks(k,'mask') for k in ['B384','Low42','RGB42']}
    rows=[]
    for name,member in sorted(by_city.items()):
        other=[i for i in all_ids if i not in member]
        line=dict(city=name,images=len(member),cars=sum(heads['B384'][i]['n'] for i in member))
        for key,group in [('only',member),('omit',other)]:
            for k,z in heads.items():
                line[f'{key}_{k}']=100*ap_from_images([z[i] for i in group])
            line[f'{key}_RGB_Low']=line[f'{key}_RGB42']-line[f'{key}_Low42']
            line[f'{key}_RGB_B']=line[f'{key}_RGB42']-line[f'{key}_B384']
        rows.append(line)
    table(OUT/'city.csv',rows)
if __name__=='__main__':
    verify()
    for kind in sys.argv[1:]:run(kind,int(os.getenv('RF_CPU_WORKERS','2')))
