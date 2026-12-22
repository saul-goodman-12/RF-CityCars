"""Are improvements larger on the side facing another car? Compare parts of the same GT car."""
from experiment import RUN,HERE,CACHE,OUT,read,table,save,sha
from dataset import get,truth,iid
from pixels import match
from citycars_lab.geometry import disk,pairs,grid384
from citycars_lab.subsets import decode,gt_small
import numpy as np,cv2,sys,json
from collections import defaultdict
from pathlib import Path
from contextlib import ExitStack
def sectors(masks):
    # Use all annotated independent cars to define sectors before looking at either prediction.
    bands=[(cv2.dilate(a,disk(2)) - cv2.erode(a,disk(2),borderType=cv2.BORDER_CONSTANT,borderValue=0)).astype(bool) for a in masks]
    cover=[cv2.dilate(a,disk(4)).astype(bool) for a in masks]
    parts=[np.zeros_like(a,bool) for a in masks]
    for (i,j),union in pairs(masks).items():
        ab=bands[i]&cover[j]
        ba=bands[j]&cover[i]
        assert np.array_equal(ab|ba,union)
        parts[i]|=ab
        parts[j]|=ba
    return [(f,b&~f) for b,f in zip(bands,parts)]

def original():
    report=read(RUN/'final/results.json')
    labels=RUN/'confirm/_annotations.coco.json'
    assert report['annotations_sha256']==sha(labels)
    doc=read(labels)
    with ExitStack() as stack:
        files={}
        for k in ('B','Shape42','RGB42','Rival42'):
            fp=RUN/(k+'_confirm')/'predictions.jsonl'
            assert sha(fp)==report['metadata'][k]['predictions_sha256']
            files[k]=map(json.loads,stack.enter_context(fp.open(encoding='utf8')))
        for im,*sets in zip(doc['images'],*files.values(),strict=True):
            assert all(row['image_id']==im['id'] for row in sets)
            yield doc,im['id'],{k:r['predictions'] for k,r in zip(files,sets)}
def fresh():
    doc,_=truth()
    for i,im in enumerate(doc['images']):
        z=get(CACHE/'base'/f'{i:03}.json.gz')
        assert z['iid']==im['id']==iid(i) and z['filename']==im['file_name']
        yield doc,iid(i),{'B':z['rows']['B384'],'RGB42':z['rows']['RGB384']}
def resample(rows,images,fields):
    ir={ii:i for i,ii in enumerate(images)}
    ind=np.array([ir[d['image']] for d in rows])
    v=np.asarray([[d[f] for f in fields] for d in rows],float)
    sample=np.random.default_rng(1218).integers(len(images),size=(1000,len(images)))
    den=np.bincount(ind,minlength=len(images))[sample].sum(1)
    sims=[]
    for cum in v.T:
        by=np.bincount(ind,weights=cum,minlength=len(images))
        sims.append(by[sample].sum(1)/den)
    mean=v.mean(0)*100
    def summary(a,b):
        return dict(points=float(a),interval=np.percentile(b,[2.5,97.5]).tolist())
    return dict(n=len(rows),images=len(set(ind)),mean_pct=dict(zip(fields,mean.tolist())),intervals={
        key:summary(x,100*y) for key,x,y in zip(fields,mean,sims)})
def analyse(which):
    cv2.setNumThreads(1)
    obj=defaultdict(list)
    ids=[]
    paired=[]
    splitrows=[]
    total_pairs=0
    for doc,im,arms in (original() if which=='old300' else fresh()):
        if not ids:
            for a in doc['annotations']:
                if not a['iscrowd']:obj[a['image_id']].append(a)
        ids.append(im)
        anns=obj[im]
        ref=arms['B']
        for items in arms.values():
            assert all(all(x[k]==y[k] for k in ['image_id','category_id','score','bbox']) for x,y in zip(ref,items,strict=True))
        anchor=match(anns,ref)
        gt=gt_small(anns)
        links=pairs(gt)
        total_pairs+=len(links)
        if not links:continue
        regions=sectors(gt)
        cached={}
        def error(key,i):
            if (key,i) not in cached:cached[key,i]=grid384(decode(arms[key][anchor[i]]))!=gt[i]
            return cached[key,i]
        for (i,j),zone in links.items():
            if i not in anchor or j not in anchor:continue
            metrics={lab:(np.count_nonzero(error(lab,i)[zone])+np.count_nonzero(error(lab,j)[zone]))/(2*int(zone.sum())) for lab in arms}
            paired.append(dict(image=im,id1=anns[i]['id'],id2=anns[j]['id'],pixels=int(zone.sum()),**metrics,
                       reduction=metrics['B']-metrics['RGB42']))
        for i,(near,other) in enumerate(regions):
            if i not in anchor or not near.any() or not other.any():continue
            rec=dict(image=im,ann=anns[i]['id'],index=anchor[i],near_n=int(near.sum()),other_n=int(other.sum()))
            for lab in arms:
                rec[lab+'_near']=float(error(lab,i)[near].mean())
                rec[lab+'_other']=float(error(lab,i)[other].mean())
            rec['near_gain']=rec['B_near']-rec['RGB42_near']
            rec['other_gain']=rec['B_other']-rec['RGB42_other']
            rec['excess']=rec['near_gain']-rec['other_gain']
            splitrows.append(rec)
        if len(ids)%50==0:print(which,len(ids),len(paired),len(splitrows),flush=True)
    assert len(ids)==len(set(ids))==(300 if which=='old300' else 240)
    table(OUT/f'pairs_{which}.csv',paired)
    table(OUT/f'sectors_{which}.csv',splitrows)
    pstats=resample(paired,ids,list(paired[0].keys())[4:])
    same=resample(splitrows,ids,list(splitrows[0].keys())[5:])
    pstats.update(total_pairs=total_pairs,improved=int(sum(r['reduction']>0 for r in paired)),
                  ties=int(sum(r['reduction']==0 for r in paired)),worse=int(sum(r['reduction']<0 for r in paired)))
    if which=='old300':assert pstats['n']==850 and pstats['improved']==638 and pstats['worse']==133
    record=dict(pair=pstats,within_car=same,script_sha=sha(Path(__file__)),frames=len(ids),
        scope='Post-hoc on old300 and repeated on new240. At 384. Box >=.5 and score >=.4, 1:1. Pair uses both cars in the union of facing zones. Within-car compares the two disjoint portions of one GT border, considering all independent neighboring GTs regardless of detection. Eligibility requires one matched car and both portions nonempty. Positive differences mean fewer errors. Equal weight per pair or car. Resample all frames together 1000 times.')
    save(OUT/f'locality_{which}.json',record)
    print('pairs',pstats['mean_pct'],pstats['n'],total_pairs,flush=True)
    print('sectors',same['n'],same['mean_pct'],same['intervals']['excess'],flush=True)
if __name__=='__main__':
    assert sys.argv[1] in ['old300','new240']
    analyse(sys.argv[1])
