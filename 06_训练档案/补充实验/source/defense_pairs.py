"""Post-hoc pair sensitivity audit, CPU-only. No images, weights or inference needed.
Usage: python -B defense_pairs.py [output.json]
Set RFDETR_PROJECT to the repository containing the original citycars_1218 run.
"""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from pycocotools import mask as mu
from scipy.optimize import linear_sum_assignment

root = Path(os.environ.get('RFDETR_PROJECT', './03_工程源码'))
sys.path.insert(0, str(root))
from citycars_lab.geometry import grid384, pairs
from citycars_lab.subsets import decode, gt_small

run = root / 'runs' / 'citycars_1218'
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_suffix('.json')
cv2.setNumThreads(1)
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def by_box(objects, predictions, threshold):
    """Assignment does not inspect either prediction mask. Maximize valid count before total box IoU."""
    if not objects or not predictions:
        return {}
    iou = mu.iou([p['bbox'] for p in predictions], [a['bbox'] for a in objects], [0]*len(objects))
    ok = (iou >= .5) & np.array([p['score'] >= threshold for p in predictions])[:,None]
    rows, cols = linear_sum_assignment(ok * (1+min(iou.shape)+iou), maximize=True)
    return {int(c):int(r) for r,c in zip(rows,cols) if ok[r,c]}

def summary(rows):
    # Each row stores both error counts and the common denominator 2 * zone pixels.
    images, slots = np.unique([r[0] for r in rows], return_inverse=True)
    counts = np.array([r[-3:] for r in rows], dtype=np.float64)
    rates = counts[:,:2] / counts[:,2:]
    n = np.bincount(slots)
    by_image = np.column_stack([np.bincount(slots, weights=x) for x in rates.T]) / n[:,None]
    def pack(v):
        return {'B_pct':100*v[0], 'RGB42_pct':100*v[1], 'delta_pp':100*(v[1]-v[0])}
    change = counts[:,1]-counts[:,0]
    return dict(pairs=len(rows), images=len(images), improved=int((change<0).sum()),
                tied=int((change==0).sum()), worse=int((change>0).sum()),
                pair_equal=pack(rates.mean(0)), image_equal=pack(by_image.mean(0)),
                pixel_equal=pack(counts[:,:2].sum(0)/counts[:,2].sum()))

def main():
    final = run/'final'
    report = load(final/'results.json')
    assert load(final/'checks.json')['results_sha256']==sha(final/'results.json')
    assert report['annotations_sha256']==sha(run/'confirm/_annotations.coco.json')
    doc = load(run/'confirm/_annotations.coco.json')
    assert len(doc['images'])==300
    truth = defaultdict(list)
    for a in doc['annotations']:
        if not a['iscrowd']:
            truth[a['image_id']].append(a)
    pairfile = final/'pairs.jsonl'
    known = defaultdict(list)
    with pairfile.open(encoding='utf-8') as f:
        for r in map(json.loads,f):
            known[r['image_id']].append(r)
    arm_paths = [run/(s+'_confirm')/'predictions.jsonl' for s in ('B','RGB42')]
    for s,path in zip(('B','RGB42'),arm_paths):
        assert sha(path)==report['metadata'][s]['predictions_sha256']
    groups = defaultdict(list)
    totals = dict(n=0,B_both=0,RGB42_both=0,rematched=0,candidates=0)
    examples=[]
    with arm_paths[0].open(encoding='utf-8') as f,arm_paths[1].open(encoding='utf-8') as g:
        for im,left,right in zip(doc['images'],map(json.loads,f),map(json.loads,g),strict=True):
            iid = im['id']
            assert iid==left['image_id']==right['image_id']
            preds = [x['predictions'] for x in (left,right)]
            totals['candidates']+=len(preds[0])
            for p,q in zip(*preds,strict=True):
                assert all(p[k]==q[k] for k in ('image_id','category_id','bbox','score'))
            objects = truth[iid]
            gt = gt_small(objects)
            areas = pairs(gt)
            if not areas:
                assert iid not in known
                continue
            anchors = {f'box_at_{thr:.2f}':by_box(objects,preds[0],thr) for thr in (.2,.4,.6)}
            cache={}
            def mask(arm,idx):
                if (arm,idx) not in cache:
                    cache[arm,idx] = grid384(decode(preds[arm][idx]))
                return cache[arm,idx]
            for ((i,j),zone),r in zip(areas.items(),known[iid],strict=True):
                ids=[objects[i]['id'],objects[j]['id']]
                assert r['gt']==ids and int(zone.sum())==r['pixels']
                totals['n']+=1
                den=2*r['pixels']
                def count(arm,idx):
                    return sum(int(np.count_nonzero(mask(arm,p)[zone]!=gt[o][zone])) for o,p in zip((i,j),idx))
                def sample(key,a,b):
                    row=(iid,*ids,count(0,a),count(1,b),den)
                    groups[key].append(row)
                    return row
                old,new=[r['arms'][s] for s in ('B','RGB42')]
                a,b=old['pred_idx'],new['pred_idx']
                if old['count']==2:
                    totals['B_both']+=1
                    row=sample('B_mask_anchor',a,a)
                    assert abs(row[-3]/den-old['error'])<1e-12
                if new['count']==2:
                    totals['RGB42_both']+=1
                    assert abs(count(1,b)/den-new['error'])<1e-12
                if old['count']==new['count']==2:
                    row=sample('common',a,b)
                    if a==b:
                        groups['same_indices'].append(row)
                        if iid==1167 and ids in [[2560,2561],[2557,2564]]:
                            examples.append(dict(image=iid,gt=ids,pred=a,zone_pixels=r['pixels'],
                                                 B_pct=100*old['error'],RGB42_pct=100*new['error']))
                    else:
                        totals['rematched']+=1
                for key,m in anchors.items():
                    if i in m and j in m:
                        sample(key,[m[i],m[j]],[m[i],m[j]])
    checks = {k:summary(v) for k,v in groups.items()}
    ref = report['pairs']['RGB42-B']
    assert totals['n']==ref['pairs'] and checks['common']['pairs']==ref['common']
    assert all(totals[s+'_both']==ref['models'][s]['both'] for s in ('B','RGB42'))
    assert abs(checks['common']['pair_equal']['delta_pp']-ref['error']['estimate']*100)<1e-9
    assert len(examples)==2
    result = dict(scope='Post-hoc diagnostics on the same 300 frames. Lower error is better. No model selection.',
        sources=dict(results=sha(final/'results.json'), pairs=sha(pairfile),predictions=[sha(p) for p in arm_paths]),
        metric='Mean binary error across both cars on their facing zone at 384. A label is one car at one pixel.',
        groups=dict(common='Both arms match both masks at 0.40 score and 0.50 mask IoU.',
                    same_indices='Common, additionally requiring identical candidate indices per GT car.',
                    B_mask_anchor='Both masks matched in B. Apply the same prediction indices to RGB42, even after a failure.',
                    box_at='Both cars assigned by score threshold and box IoU >= 0.50. Keep identical indices across arms. No mask-based screening.'),
        averaging='Pair equal. Image equal averages the pair means within each qualifying image first. Pixel equal pools all label counts, counting a repeated car once per qualifying pair.',
        limits='All groups are conditional on the listed matches. Neither a new held-out set nor a result over every pair.',
        totals=totals,checks=checks,examples=examples)
    out.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    print(totals)
    for k,x in checks.items():
        print(k,x['pairs'],x['images'],x['improved'],x['tied'],x['worse'],
              *[[round(v,3) for v in x[m].values()] for m in ('pair_equal','image_equal','pixel_equal')])
    print(examples)
if __name__=='__main__':
    main()
