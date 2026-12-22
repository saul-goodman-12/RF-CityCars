"""Check whether a failure at the image edge generalizes. Fixed detection anchors. No selection."""
from experiment import OUT,RUN,CACHE,save,read,table
from dataset import truth,get
from pixels import match
from locality import resample
import csv,sys,numpy as np
from pycocotools import mask as mu
from collections import defaultdict
def measurements(which):
    if which=='old300':
        doc=read(RUN/'confirm/_annotations.coco.json')
        with (OUT/'pixel_objects.csv').open(encoding='utf-8-sig') as f:
            rows=[dict(image=int(r['image']),ann=int(r['ann']),base=float(r['B_iou']),final=float(r['RGB_iou'])) for r in csv.DictReader(f)]
    else:
        doc,_=truth()
        by=defaultdict(list)
        for a in doc['annotations']:
            if not a['iscrowd']:by[a['image_id']].append(a)
        rows=[]
        for slot,im in enumerate(doc['images']):
            data=get(CACHE/'base'/f'{slot:03d}.json.gz')
            assert data['filename']==im['file_name'] and data['iid']==im['id']
            obj=by[im['id']]
            a,b=(data['rows'][x] for x in ('B384','RGB384'))
            for i,j in match(obj,a).items():
                assert a[j]['bbox']==b[j]['bbox'] and a[j]['score']==b[j]['score']
                s,t=mu.iou([a[j]['segmentation'],b[j]['segmentation']],[obj[i]['segmentation']],[0])[:,0]
                rows.append(dict(image=im['id'],ann=obj[i]['id'],base=float(s),final=float(t)))
    ids=[im['id'] for im in doc['images']]
    gt={a['id']:a for a in doc['annotations']}
    for r in rows:
        x,y,w,h=gt[r['ann']]['bbox']
        dist=min(x,y,2048-x-w,1024-y-h)
        r.update(edge=int(dist<=11),border_distance=dist,gain=r['final']-r['base'],decline=int(r['final']<r['base']))
    def summaries(data):
        result=resample(data,ids,['base','final','gain','decline'])
        result['worse']=sum(r['decline'] for r in data)
        return result
    summary={s:summaries(data) for s,data in [('edge',[r for r in rows if r['edge']]),('inside',[r for r in rows if not r['edge']]),('all',rows)]}
    summary['all']['touching_zero']=sum(r['border_distance']==0 for r in rows)
    summary['note']='Exploratory after selecting an illustration. Exact border contact gave an empty group on old300 (minimum annotation margin 5). Use the existing boundary width 11px to group by native GT bbox proximity to an image edge. Not inferred physical truncation or cause. Score >=.40 and box IoU >=.50 one-to-one, equally weighted masks.'
    print(which,{k:[v['n'],v['worse'],v['mean_pct']['gain']] for k,v in summary.items() if k!='note'})
    save(OUT/f'edge_{which}.json',summary)
    table(OUT/f'edge_{which}.csv',rows)
if __name__=='__main__':
    assert sys.argv[1] in ('old300','new240')
    measurements(sys.argv[1])
