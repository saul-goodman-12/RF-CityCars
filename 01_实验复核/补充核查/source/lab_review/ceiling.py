"""Maximum possible per-instance IoU inside fixed refinement crops. This is not an AP upper bound."""
from experiment import RUN,OUT,CACHE,read,save,table,sha
from dataset import truth,get
from pixels import match
from citycars_lab.subsets import decode
from pycocotools import mask as mu
from collections import defaultdict
from pathlib import Path
import json,numpy as np,sys
def box(det):
    x,y,w,h=map(int,mu.toBbox(det['segmentation']))
    if det['score']<.20 or int(mu.area(det['segmentation']))<9 or min(w,h)<3:return None
    dx=max(7,round(.20*w))
    dy=max(7,round(.20*h))
    return max(0,x-dx),max(0,y-dy),min(2048,x+w+dx),min(1024,y+h+dy)
def frames(which):
    if which=='old300':
        p=RUN/'confirm/_annotations.coco.json'
        report=read(RUN/'final/results.json')
        assert sha(p)==report['annotations_sha256']
        doc=read(p)
        paths=[RUN/f'{nm}_confirm/predictions.jsonl' for nm in ['B','RGB42']]
        with paths[0].open(encoding='utf8') as fb,paths[1].open(encoding='utf8') as fr:
            for im,b,r in zip(doc['images'],map(json.loads,fb),map(json.loads,fr),strict=True):
                assert im['id']==b['image_id']==r['image_id']
                yield doc,im['id'],b['predictions'],r['predictions']
    else:
        doc,_=truth()
        for slot,im in enumerate(doc['images']):
            data=get(CACHE/'base'/f'{slot:03d}.json.gz')
            assert data['iid']==im['id'] and data['filename']==im['file_name']
            yield doc,im['id'],data['rows']['B384'],data['rows']['RGB384']
def analyse(which):
    objects=defaultdict(list)
    rows=[]
    for doc,iid,coarse,after in frames(which):
        if not objects:
            for gt in doc['annotations']:
                if not gt['iscrowd']:objects[gt['image_id']].append(gt)
        truth_here=objects[iid]
        for i,j in match(truth_here,coarse).items():
            gt=truth_here[i]
            b=box(coarse[j])
            if b is None:raise AssertionError('No editable crop for this anchor')
            x,y,r,t=b
            seg=gt['segmentation']
            if isinstance(seg['counts'],list):seg=mu.frPyObjects(seg,*seg['size'])
            rect=mu.frPyObjects(np.array([[x,y,r-x,t-y]],np.float64),1024,2048)[0]
            inter=int(mu.area(mu.merge([rect,seg],intersect=True)))
            area=int(mu.area(seg))
            assert area==gt['area']
            info=[coarse[j]['segmentation'],after[j]['segmentation']]
            for m in info:
                assert mu.area(mu.merge([m,rect],intersect=True))==mu.area(m)
            start,finish=[float(k) for k in mu.iou(info,[seg],[0])[:,0]]
            bound=inter/area
            assert max(start,finish)<=bound+1.e-10
            if len(rows)<20 or gt['id'] in [192,2139]:
                assert inter==decode(gt)[y:t,x:r].sum()
            rows.append(dict(image=iid,ann=gt['id'],index=j,left=x,top=y,right=r,bottom=t,pixels=area,outside=area-inter,
                   upper_iou=bound,base=start,final=finish))
    assert len(rows)==(1468 if which=='old300' else 1347)
    table(OUT/f'crop_ceiling_{which}.csv',rows)
    def summarize(items):
        n=len(items)
        avg=lambda k:sum(i[k] for i in items)/n
        return dict(n=n,any_outside=sum(i['outside']>0 for i in items),all_inside=sum(i['outside']==0 for i in items),
              max_lt_95=sum(i['upper_iou']<.95 for i in items),max_lt_75=sum(i['upper_iou']<.75 for i in items),
              mean_max=avg('upper_iou'),mean_B=avg('base'),mean_RGB42=avg('final'))
    out=dict(all=summarize(rows),worse=summarize([r for r in rows if r['final']<r['base']]),
         illustration=[r for r in rows if r['ann'] in [192,2139]] if which=='old300' else [],
         note='Native GT pixels inside the editable rectangle divided by all target pixels. Condition on box matches score >=.4 and box IoU >=.5. Assumes arbitrary perfect output inside the rectangle. Not an AP estimate and not a computationally achievable score.')
    save(OUT/f'crop_ceiling_{which}.json',out)
    print(which,out,flush=True)
if __name__=='__main__':
    for s in ['old300','new240']:analyse(s)
