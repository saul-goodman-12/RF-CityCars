"""Paired-image inference conditional on trained checkpoints, never model selection."""
from score_panel import REC,LOCAL,HERE,OUT,read,save,table,sha,blockpath,unpack,ap_from_images,paired_ap,np,ProcessPoolExecutor,os,Path,PANELS,KEYS
PAIRS=[
 ('T672_672','T384_672','training_at_672'),
 ('E14T672_672','T384_672','step2100'),
 ('E20T672_672','E20T384_672','step3000'),
 ('T672_384','T384_384','training_at_384'),
 ('T672_864','T384_864','training_at_864'),
 ('T384_672','T384_384','inference_384_to_672_old'),
 ('T672_672','T672_384','inference_384_to_672_new'),
 ('T384_864','T384_672','inference_672_to_864_old'),
 ('T672_864','T672_672','inference_672_to_864_new'),
 ('T672_672','T384_384','both_changed'),
 ('T672_672R','T672_672','refiner_on_new'),
 ('T384_672R','T384_672','refiner_on_old'),
 ('T672_672R','T384_672R','training_at_672_r'),
 ('T672_672R','T672_864','refiner_vs_864_new'),
 ('T384_672R','T384_864','refiner_vs_864_old'),
 ('T672_672','T384_672R','training_vs_refinement')]
def sources(name,kind):
    return name.removesuffix('R') if kind=='box' else name
def draw(blocks,ids):
    # Same ordering and same pseudorandom image indices for each variant.
    ordered=[blocks[i] for i in ids]
    support=np.array([z['n'] for z in ordered])
    assert support.sum()>0
    rng=np.random.default_rng(1218)
    indexes=rng.integers(len(ids),size=(1000,len(ids)))
    assert np.all(support[indexes].sum(1)>0)
    observed=ap_from_images(ordered)
    reps=np.array([ap_from_images([ordered[i] for i in idx]) for idx in indexes.tolist()])
    assert np.all(np.isfinite(reps)) and 0<=reps.min()<=reps.max()<=1.000001
    return observed,reps,support
def store(panel,name,kind):
    return LOCAL/'resamples'/panel/f'{sources(name,kind)}_{kind}.npz'
def worker(task):
    panel,name,kind=task
    src=blockpath(panel,name,kind)
    saved=store(panel,name,kind)
    info=read(REC/f'{panel}_scores.json')[name]
    assert sha(src)==info[kind+'_data']
    saved.parent.mkdir(exist_ok=True,parents=True)
    panel_info=read(REC/'panels.json')[panel]
    scope='adjacent' if kind=='boundary' else 'all'
    ids=panel_info['groups'][scope]
    if saved.exists():
        with np.load(saved,allow_pickle=False) as z:
            if z['source'].item()==sha(src) and z['script'].item()==sha(Path(__file__)) and np.array_equal(z['ids'],ids):
                return task
    obs,arr,counts=draw(unpack(panel,name,kind),ids)
    assert abs(info[kind][scope]['AP']-obs)<1e-10
    np.savez_compressed(saved,source=sha(src),script=sha(Path(__file__)),observed=obs,values=arr,counts=counts,ids=ids)
    return task
def values(panel,name,kind):
    src=sources(name,kind)
    with np.load(store(panel,name,kind),allow_pickle=False) as z:
        assert z['script'].item()==sha(Path(__file__)) and z['source'].item()==sha(blockpath(panel,src,kind))
        return dict(estimate=float(z['observed'])*100,values=z['values']*100,counts=z['counts'],ids=z['ids'])
def estimate(panel,kind,a,b,label):
    x=values(panel,a,kind)
    y=values(panel,b,kind)
    assert np.array_equal(x['ids'],y['ids']) and np.array_equal(x['counts'],y['counts'])
    lo,hi=np.percentile(x['values']-y['values'],[2.5,97.5])
    return dict(panel=panel,comparison=label,metric=kind,scope='adjacent' if kind=='boundary' else 'all',
                n=len(x['ids']),objects=int(x['counts'].sum()),candidate=a,reference=b,candidate_ap=x['estimate'],
                reference_ap=y['estimate'],delta=x['estimate']-y['estimate'],low=float(lo),high=float(hi))
def validate(panel,rows):
    first=rows[0]
    a,b=first['candidate'],first['reference']
    raw={k:unpack(panel,k,'mask') for k in [b,a]}
    ids=read(REC/'panels.json')[panel]['groups']['all']
    small=paired_ap(raw,ids,25)[a+'-'+b]
    left,right=[values(panel,k,'mask')['values'][:25] for k in [a,b]]
    assert abs(small['estimate']*100-first['delta'])<1e-9
    np.testing.assert_allclose(np.percentile(left-right,[2.5,97.5]),np.array(small['interval'])*100,rtol=0,atol=1e-8)
    if panel=='prior':
        old=read(OUT/'deployment_paired.json')['comparisons']
        past=next(s for s in old if s['kind']=='mask' and s['left']=='RGB672' and s['right']=='B672')
        repl=next(s for s in rows if s['comparison']=='refiner_on_old' and s['metric']=='mask')
        for x,y in [('difference','delta'),('lo','low'),('hi','high')]:assert abs(past[x]-repl[y])<1.e-8
def main():
    for panel in PANELS:
        jobs=[]
        tests=[]
        for kind in ['mask','box','boundary']:
            for a,b,lab in PAIRS:
                if kind=='box' and (a.endswith('R') or b.endswith('R')):continue
                if kind=='boundary' and (a.startswith('E') or b.startswith('E')):continue
                tests.append((panel,kind,a,b,lab))
                for key in [a,b]:
                    t=(panel,sources(key,kind),kind)
                    if t not in jobs:jobs.append(t)
        with ProcessPoolExecutor(max_workers=int(os.environ.get('CV_RESAMPLE_WORKERS','2'))) as pool:
            for k,row in enumerate(pool.map(worker,jobs),1):
                if k%4==0:print('bootstrap',k,len(jobs),row,flush=True)
        rows=[estimate(*test) for test in tests]
        validate(panel,rows)
        table(REC/f'{panel}_paired.csv',rows)
        save(REC/f'{panel}_paired.json',dict(primary=panel=='fresh',draws=1000,seed=1218,method='Whole-image paired percentile bootstrap, AP points. No adjustment for exploratory contrasts, conditional on fixed trained states.',
             source=sha(REC/f'{panel}_scores.json'),script=sha(Path(__file__)),comparisons=rows))
        print('first comparison',rows[0],flush=True)
if __name__=='__main__':main()
