"""CPU-only regression checks using pre-existing predictions. No new evaluation data are scored here."""
from design import REC,HERE,LOCAL,CACHE,REF,OUT,sha,save,read,seq,check,csvread
from inputs import recipe,checkpoint,ORIGINAL,KEYS,mapping,SOURCES
from panels import labels,images
from dataset import get
import score_panel as sc
import paired as pp
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
def main():
    assert len(set(KEYS))==len(KEYS)==11
    assert not (set(map(seq,images('prior'))) & set(map(seq,images('fresh'))))
    assert recipe()['model_config.resolution']==(384,672)
    x=checkpoint('T384',REF/'best.pt')
    y=checkpoint('E20T384',REF/'last.ckpt')
    assert set(x)==set(y) and all(x[k].shape==y[k].shape for k in x)
    del x,y
    old=csvread(OUT/'detector_audit.csv')
    assert sha(OUT/'detector_audit.csv')==read(OUT/'detector_meta.json')['table_sha']
    gt,sub=labels('prior')
    tests=['T384_672','T384_672R']
    all_rows={k:[] for k in tests}
    for i,info in enumerate(old):
        path=CACHE/'base'/f'{i:03d}.json.gz'
        assert sha(path)==info['sha']
        row=get(path)
        assert row['filename']==images('prior')[i] and row['iid']==7001+i
        for k in tests:all_rows[k].extend(row['rows'][ORIGINAL[k]])
    sc.check_fixed(*all_rows.values())
    print('Verified old ledger, checkpoints and fixed detections.', flush=True)
    with TemporaryDirectory(dir=LOCAL) as tmp,patch.object(sc,'LOCAL',Path(tmp)),patch.object(pp,'LOCAL',Path(tmp)):
        store={}
        refs={}
        for key,rows in all_rows.items():
            out=sc.evaluate_model('prior',key,gt,sub,rows,store.get(tests[0]))
            store[key]=out
            vals=sc.concise('prior',out)
            refs[key]=vals
            print('Matched previous full evaluation for',key,vals['mask'],flush=True)
        b,a=tests
        res={key:pp.draw(sc.unpack('prior',key,'mask'),sub['all']) for key in tests}
        diff=res[a][1]-res[b][1]
        lo,hi=np.percentile(diff*100,[2.5,97.5])
        ap=refs[a]['mask']-refs[b]['mask']
        prev=next(r for r in read(OUT/'deployment_paired.json')['comparisons'] if r['left']=='RGB672' and r['right']=='B672' and r['kind']=='mask')
        np.testing.assert_allclose([ap,lo,hi],[prev[n] for n in ('difference','lo','hi')],rtol=0,atol=1e-8)
        print('Matched prior paired intervals',ap,lo,hi,flush=True)
        save(REC/'method_check.json',dict(panel='prior',algorithms='Same full metrics and 1000 paired image bootstrap as earlier, using 240 old frames. No fresh scores used.',examples=refs,delta=ap,low=float(lo),high=float(hi),scripts={n:sha(HERE/n) for n in ['score_panel.py','paired.py','check_methods.py']}))
if __name__=='__main__':main()
