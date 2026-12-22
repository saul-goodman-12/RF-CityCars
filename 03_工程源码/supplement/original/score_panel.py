"""Offline full-image COCO and paired image bootstrap. Does not run models or read image files."""
from design import HERE,OUT,REC,CACHE,LOCAL,BASE,save,sha,read,table,csvread,check
from inputs import KEYS,SOURCES,SIZES,ORIGINAL,mapping
from panels import labels,images, PANELS,image_id
from dataset import get
from citycars_lab.metrics import evaluate,ap_from_images
from citycars_refine.score import size_ap
from citycars_refine.comparisons import paired_ap
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,cv2,sys,os,json
cv2.setNumThreads(1)
def retrieve(panel,key):
    f=audit_path=REC/f'detect_{key}_{panel}.csv'
    meta=read(REC/f'forward_{key}.json')
    assert sha(audit_path)==meta[panel]
    assert sha(REC/'protocol.json')==meta['plan']
    assert meta['source']==key and meta['sha']==read(REC/'fit_comparison.json')['versions'][key]
    assert meta['code']==sha(HERE/'infer.py')
    rows=csvread(f)
    output={k:[] for k in mapping(key)}
    for slot,(name,b) in enumerate(zip(images(panel),rows,strict=True)):
        idx=image_id(panel,slot)
        assert b['filename']==name and int(b['iid'])==idx
        reuse=panel=='prior' and key=='T384'
        path=(CACHE/'base' if reuse else LOCAL/'pred'/panel/key)/f'{slot:03d}.json.gz'
        assert b['sha']==sha(path)
        d=get(path)
        assert d['filename']==name and d['iid']==idx
        cur={k:d['rows'][v] for k,v in ORIGINAL.items()} if reuse else d['rows']
        assert set(cur)==set(output)
        for k,seq in cur.items():
            assert len(seq)==int(b[k]) and all(t['image_id']==idx and t['category_id']==1 for t in seq)
            output[k].extend(seq)
    return output
def blockpath(panel,label,kind):
    return LOCAL/'blocks'/panel/f'{label}_{kind}.npz'
def store_blocks(panel,label,kind,blocks,ids):
    dest=blockpath(panel,label,kind)
    dest.parent.mkdir(parents=True,exist_ok=True)
    pred=np.asarray([len(blocks[i]['scores']) for i in ids])
    np.savez_compressed(dest,ids=ids,counts=[blocks[i]['n'] for i in ids],cuts=pred.cumsum(),
         scores=np.concatenate([blocks[i]['scores'] for i in ids]),
         tp=np.concatenate([blocks[i]['tp'] for i in ids],axis=1),
         fp=np.concatenate([blocks[i]['fp'] for i in ids],axis=1))
    return sha(dest)
def unpack(panel,label,kind):
    path=blockpath(panel,label,kind)
    with np.load(path,allow_pickle=False) as z:
        ids,counts,cuts,scores,tp,fp=[z[k] for k in ['ids','counts','cuts','scores','tp','fp']]
    return {int(i):dict(n=int(n),scores=scores[l:r],tp=tp[:,l:r],fp=fp[:,l:r]) for i,n,l,r in zip(ids,counts,[0]+cuts[:-1].tolist(),cuts,strict=True)}
def check_fixed(a,b):
    for x,y in zip(a,b,strict=True):
        assert all(x[k]==y[k] for k in ['image_id','score','category_id','bbox'])
def evaluate_model(panel,lab,gt,sub,pred,shared):
    info={'label':lab,'predictions':len(pred)}
    for k in ('box','mask','boundary'):
        if k=='box' and shared is not None:
            info['box']=shared['box']
            info['box_data']=shared['box_data']
            continue
        scores,blocks=evaluate(gt,pred,k,sub)
        info[k]=scores
        ids=sub['all']
        info[k+'_data']=store_blocks(panel,lab,k,blocks,ids)
        fresh=unpack(panel,lab,k)
        assert all(abs(ap_from_images([fresh[i] for i in v])-scores[group]['AP'])<1e-10 for group,v in sub.items())
    info['sizes']=size_ap(gt,pred,info['mask']['all']['AP'])
    if panel=='prior' and lab in ORIGINAL:
        existing=read(OUT/'deployment.json')[ORIGINAL[lab]]
        for f in ('mask','box','boundary','sizes'):assert info[f]==existing[f]
    return info
def concise(kind,m):
    a=m['mask']['all']
    return dict(panel=kind,label=m['label'],frames=a['images'],positives=a['positives'],preds=m['predictions'],
              box=m['box']['all']['AP']*100,mask=a['AP']*100,mask50=100*a['AP50'],mask75=100*a['AP75'],
              boundary_all=m['boundary']['all']['AP']*100,boundary_adj=m['boundary']['adjacent']['AP']*100,
              **{k:v*100 for k,v in m['sizes'].items()})
def eval_group(panel,key):
    gt,sub=labels(panel)
    ops=retrieve(panel,key)
    scores={}
    for name in mapping(key):
        ref=None
        if name.endswith('R'):
            check_fixed(ops[name[:-1]],ops[name])
            ref=scores[name[:-1]]
        stats=evaluate_model(panel,name,gt,sub,ops[name],ref)
        scores[name]=stats
        summary=concise(panel,stats)
        print(panel,name,'Box',round(summary['box'],3),'Mask',round(summary['mask'],3),flush=True)
    save(REC/f'group_{panel}_{key}.json',dict(source=sha(REC/f'forward_{key}.json'),script=sha(Path(__file__)),metrics=scores))
    return scores
def combine(panel):
    all_stats={}
    for key in SOURCES:
        item=read(REC/f'group_{panel}_{key}.json')
        assert item['source']==sha(REC/f'forward_{key}.json') and item['script']==sha(Path(__file__))
        all_stats.update(item['metrics'])
    assert list(all_stats)==KEYS
    save(REC/f'{panel}_scores.json',all_stats)
    table(REC/f'{panel}_scores.csv',[concise(panel,d) for d in all_stats.values()])
    return all_stats
def jobpair(task):
    panel,key=task
    flag=REC/f'group_{panel}_{key}.json'
    if flag.exists():
        d=read(flag)
        if d['source']==sha(REC/f'forward_{key}.json') and d['script']==sha(Path(__file__)):
            return panel,key
    eval_group(panel,key)
    return panel,key
def main():
    check()
    tasks=[(p,k) for p in PANELS for k in SOURCES]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('CV_SCORE_WORKERS','2'))) as pool:
        for p,k in pool.map(jobpair,tasks):print('scored',p,k,flush=True)
    for p in PANELS:combine(p)
if __name__=='__main__':main()
