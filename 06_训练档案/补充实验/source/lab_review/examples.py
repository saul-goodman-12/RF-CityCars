"""Static scientific diagrams: convert mutually exclusive error labels to pixel-grid run paths.
No source photographs are copied. Examples are deliberately illustrative of noticeable changes.
"""
import json,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2
from experiment import CACHE,OUT,HERE,RUN,read,save,sha,table
from citycars_lab.subsets import decode
from pixels import match
def shape(m):
    # Integer-edge pixel runs. Summed rectangle areas must reproduce the exact statistic.
    h,w=m.shape
    padding=np.pad(m.astype(np.int8),((0,0),(1,1)))
    d=np.diff(padding,axis=1)
    y,x=np.where(d>0)
    z,r=np.where(d<0)
    assert np.array_equal(y,z) and int(np.sum(r-x))==int(m.sum())
    return ''.join('M%d %dh%dv1H%dz'%(l,t,l2-l,l) for t,l,l2 in zip(y,x,r))
def example(a,dets,candidate):
    i,j=candidate['ann'],candidate['index']
    t=decode(a).astype(bool)
    p,q=(decode(d[j]).astype(bool) for d in dets)
    l,u,w,h=cv2.boundingRect((t|p|q).astype(np.uint8))
    blocks=[]
    for pred,key in [(p,'B_iou'),(q,'RGB_iou')]:
        tp=t&pred
        fn=t&~pred
        fp=pred&~t
        iou=tp.sum()/(tp.sum()+fn.sum()+fp.sum())
        assert abs(iou-candidate[key])<1.e-12
        sub=np.s_[u:u+h,l:l+w]
        row={k:shape(m[sub]) for k,m in [('correct',tp),('missed',fn),('extra',fp)]}
        blocks.append(dict(tp=int(tp.sum()),fn=int(fn.sum()),fp=int(fp.sum()),iou=float(iou),parts=row))
    return dict(image=candidate['image'],ann=i,index=j,score=candidate['score'],width=w,height=h,
        x=l,y=u,before=blocks[0],after=blocks[1],change=candidate['delta'],
        corrected=int(((p!=q)&(q==t)).sum()),harmed=int(((p!=q)&(q!=t)).sum()))
def main():
    meta=read(OUT/'pixel_diagnostic.json')
    gt=read(RUN/'confirm/_annotations.coco.json')
    truth={a['id']:a for a in gt['annotations'] if not a['iscrowd']}
    group=defaultdict(list)
    for a in truth.values():group[a['image_id']].append(a)
    with (OUT/'pixel_objects.csv').open(encoding='utf-8-sig') as f:
        rows=[{k:(int(v) if k in ('image','ann','index','gt_pixels') else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]
    assert len(rows)==meta['all']['n']
    def usable(item):
        a=truth[item['ann']]
        x,y,w,h=a['bbox']
        return item['gt_pixels']>=4096 and item['B_iou']>=.5 and .7<=w/h<=2.5
    keep=[r for r in rows if usable(r)]
    picks=[]
    for sign in [1,-1]:
        vals=sorted([r for r in keep if sign*r['delta']>0],key=lambda t:(abs(t['delta']),t['ann']))
        n=round(.9*(len(vals)-1))
        picks.append(dict(**vals[n],rank=n+1,pool=len(vals)))
    choose={v['image'] for v in picks}
    subset=defaultdict(list)
    for k,arm in enumerate(['B','RGB42']):
        f=RUN/(arm+'_confirm')/'predictions.jsonl'
        assert sha(f)==meta['source_sha'][k]
        with f.open(encoding='utf8') as stream:
            for row in map(json.loads,stream):
                if row['image_id'] in choose:subset[row['image_id']].append(row['predictions'])
    samples=[]
    for row in picks:
        pr=subset[row['image']]
        a=truth[row['ann']]
        objects=group[row['image']]
        assert match(objects,pr[0])[objects.index(a)]==row['index']
        res=example(a,pr,row)
        assert res['corrected']==row['add_right']+row['remove_right']
        assert res['harmed']==row['add_wrong']+row['remove_wrong']
        res.update(rank=row['rank'],pool=row['pool'])
        samples.append(res)
    save(CACHE/'example_geometry.json',samples)
    for item in samples:
        for k in ['before','after']:item[k].pop('parts')
    evidence=dict(n_selected=2,available=len(keep),examples=samples,
       selection='From the fixed 1468, GT area >=4096, initial mask IoU >=.5, GT width/height in [.7,2.5]. Within each sign pick the nearest 90th percentile by absolute change, ties by GT id. Displayed examples are not averages.')
    save(OUT/'example_counts.json',evidence)
    print(evidence)
    bins=[]
    for a,b in [(.4,.6),(.6,.8),(.8,.9),(.9,1.0001)]:
        sub=[r for r in rows if a<=r['score']<b]
        bins.append(dict(min_score=a,upper=min(b,1),n=len(sub),B=np.mean([r['B_iou'] for r in sub]),RGB=np.mean([r['RGB_iou'] for r in sub]),worse=sum(r['delta']<0 for r in sub)))
    table(OUT/'confidence_bands.csv',bins)
if __name__=='__main__':main()
