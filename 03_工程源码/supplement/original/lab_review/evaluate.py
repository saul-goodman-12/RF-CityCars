"""COCO AP for fixed controls. Every prediction is retained including empty masks and low scores."""
from experiment import RUN,OUT,HERE,CACHE,verify,sha,table,save,read,ALL,SEEDS
from dataset import truth,get,iid
from extra_plan import TIMING,COCO,confirm
from citycars_refine.score import size_ap
from citycars_lab.metrics import evaluate,ap_from_images
from citycars_lab.encoding import pack_mask
from pathlib import Path
import csv,sys,numpy as np,cv2
from pycocotools import mask as mu
def validated_rows(source):
    meta=read(OUT/(source+'_meta.json'))
    path=OUT/(source+'_audit.csv')
    assert sha(path)==meta['table_sha'] and meta['plan']==sha(OUT/'plan.json')
    with path.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==240
    return rows
def fixed(before,after):
    assert all(all(u[k]==v[k] for k in ['bbox','score','image_id','category_id']) for u,v in zip(before,after,strict=True))
def datafile(kind,i,doc,validated):
    fp=CACHE/kind/f'{i:03d}.json.gz'
    assert sha(fp)==validated[i]['sha']
    rec=get(fp)
    assert rec['iid']==iid(i)==doc['images'][i]['id']
    assert rec['filename']==doc['images'][i]['file_name']==validated[i]['f']
    return rec
def pack_blocks(key,metric,blocks):
    ids=sorted(blocks)
    assert ids==list(range(iid(0),iid(240)))
    nums=np.array([blocks[i]['n'] for i in ids])
    scores=np.concatenate([blocks[i]['scores'] for i in ids])
    tp=np.concatenate([blocks[i]['tp'] for i in ids],1)
    fp=np.concatenate([blocks[i]['fp'] for i in ids],1)
    cuts=np.cumsum([len(blocks[i]['scores']) for i in ids])
    path=CACHE/'blocks'/f'{key}_{metric}.npz'
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path,n=nums,s=scores,tp=tp,fp=fp,cuts=cuts,ids=ids)
def unpack_blocks(key,metric):
    path=CACHE/'blocks'/f'{key}_{metric}.npz'
    with np.load(path,allow_pickle=False) as z:
        n,s,tp,fp,cuts,ids=(z[k] for k in ['n','s','tp','fp','cuts','ids'])
    return {int(i):{'n':int(nn),'scores':s[l:r],'tp':tp[:,l:r],'fp':fp[:,l:r]} for i,nn,l,r in zip(ids,n,[0]+cuts[:-1].tolist(),cuts,strict=True)}
def score(key,gt,pred,groups,shared=None,multi=False):
    # Shared box results are reused only after per-proposal equality checks.
    if shared is not None:
        fixed(shared[0],pred)
        box=shared[1]
    else:box,_=evaluate(gt,pred,'box',groups)
    rec=dict(key=key,detections=len(pred),box=box)
    for kind in (['mask'] if multi else ['mask','boundary']):
        scores,blocks=evaluate(gt,pred,kind,groups)
        rec[kind]=scores
        pack_blocks(key,kind,blocks)
        again=unpack_blocks(key,kind)
        for name,ids in groups.items():
            assert abs(ap_from_images([again[i] for i in ids])-scores[name]['AP'])<1.e-10
    if not multi:
        rec['sizes']=size_ap(gt,pred,rec['mask']['all']['AP'])
    print('scored',key,round(100*rec['mask']['all']['AP'],3),
        round(100*rec['boundary']['adjacent']['AP'],3) if not multi else '',flush=True)
    return rec
def quick(items):
    results=[]
    for label,a in items.items():
        x=a['mask']['all']
        row=dict(model=label,frames=x['images'],positives=x['positives'],predictions=a['detections'],box=100*a['box']['all']['AP'],
                 mask=100*x['AP'],ap50=100*x['AP50'],ap75=100*x['AP75'],precision=100*x['precision'],recall=100*x['recall'])
        if 'boundary' in a:
            row.update(adj_boundary=100*a['boundary']['adjacent']['AP'],all_boundary=100*a['boundary']['all']['AP'],
                       **{k:100*v for k,v in a['sizes'].items()})
        results.append(row)
    return results
def cars(which):
    gt,groups=truth()
    proof=validated_rows('detector')
    measures=TIMING if which=='deployment' else ['B384']+[f'{a}{s}' for s in SEEDS for a in ALL]
    if which=='ablation':
        runs=validated_rows('ablations')
        assert sha(OUT/'fit_audit.csv')==read(OUT/'ablations_meta.json')['train']
    preds={k:[] for k in measures}
    for i in range(240):
        rec=datafile('base',i,gt,proof)
        origin=rec['rows']['B384']
        if which=='deployment':
            for key in measures:preds[key].extend(rec['rows'][key])
        else:
            ab=datafile('ablation',i,gt,runs)
            preds['B384'].extend(origin)
            for key,updates in ab['updates'].items():
                local=list(origin)
                for j,(seg,band) in zip(ab['indices'],updates,strict=True):
                    local[j]=dict(local[j],segmentation=seg,inner_strip=band)
                if key=='RGB42':assert local==rec['rows']['RGB384']
                preds[key].extend(local)
    summary={}
    for key,pr in preds.items():
        base='B'+key[-3:] if which=='deployment' else 'B384'
        shared=None if key==base else (preds[base],summary[base]['box'])
        summary[key]=score(key,gt,pr,groups,shared)
    if which=='ablation' and (OUT/'deployment.json').exists():
        dep=read(OUT/'deployment.json')
        for base,tag in [('B384','B384'),('RGB384','RGB42')]:
            for col in ('mask','boundary','sizes','box'):
                assert dep[base][col]==summary[tag][col]
    save(OUT/f'{which}.json',summary)
    table(OUT/f'{which}.csv',quick(summary))
def transfer():
    runs=validated_rows('transfer')
    gt,_=truth(3)
    rows=[datafile('multi',i,gt,runs) for i in range(240)]
    records={}
    for k,nm in COCO.items():
        doc,groups=truth(k)
        block=dict(all=groups['all'])
        orig=None
        for arm in ['A','Refined']:
            key=nm+'_'+arm
            pr=[d for row in rows for d in row[arm][nm]]
            records[key]=score(key,doc,pr,block,orig,True)
            if orig is None:orig=(pr,records[key]['box'])
    save(OUT/'transfer.json',records)
    table(OUT/'transfer.csv',quick(records))
if __name__=='__main__':
    verify()
    confirm()
    cv2.setNumThreads(1)
    for mode in sys.argv[1:]:
        if mode=='transfer':transfer()
        else:
            assert mode in ['deployment','ablation']
            cars(mode)
        print('PASS',mode,flush=True)
