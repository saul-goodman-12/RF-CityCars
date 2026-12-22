"""Explore the gap between supervised training patches and the regions actually refined.
No training patches are constructed here. Replay the training association for counting only,
after inference with fixed masks. Never feed the associations back into predictions or ranking.
"""
from collections import defaultdict
from types import SimpleNamespace
from pathlib import Path
import csv
from experiment import HERE,RUN,CACHE,OUT,read,save,sha,table,verify
from dataset import truth,get,iid
from citycars_refine.roi import assign
def main():
    p=verify()
    base=read(OUT/'detector_meta.json')
    assert sha(OUT/'detector_audit.csv')==base['table_sha']
    assert sha(OUT/'ablations_audit.csv')==read(OUT/'ablations_meta.json')['table_sha']
    with (OUT/'detector_audit.csv').open(encoding='utf-8-sig') as f:base_sha=[r['sha'] for r in csv.DictReader(f)]
    with (OUT/'ablations_audit.csv').open(encoding='utf-8-sig') as f:new_sha=[r['sha'] for r in csv.DictReader(f)]
    gt,_=truth()
    objects=defaultdict(list)
    for ann in gt['annotations']:
        if not ann['iscrowd']:objects[ann['image_id']].append(ann)
    rows=[]
    for i,f in enumerate(p['files']):
        b=CACHE/'base'/f'{i:03d}.json.gz'
        a=CACHE/'ablation'/f'{i:03d}.json.gz'
        assert sha(a)==new_sha[i] and sha(b)==base_sha[i]
        base,ab=get(b),get(a)
        assert base['filename']==f==ab['filename'] and base['iid']==iid(i)==ab['iid']
        pred=base['rows']['B384']
        patches=[SimpleNamespace(index=k) for k in ab['indices']]
        truth_here=objects[iid(i)]
        pairs=assign(truth_here,pred,patches)
        assert len(pairs)==len({v['id'] for v in pairs.values()}) and len(pairs)<=min(len(patches),len(truth_here))
        rows.append(dict(image=iid(i),cars=len(truth_here),crops=len(patches),matched=len(pairs),
                         others=len(patches)-len(pairs),gt_without_link=len(truth_here)-len(pairs)))
    table(OUT/'coverage.csv',rows)
    def report(n,cars,patches,pairs):
        return dict(images=n,cars=cars,crops=patches,matched=pairs,unmatched_crops=patches-pairs,
                    unmatched_targets=cars-pairs,portion_of_crops=pairs/patches,portion_of_targets=pairs/cars)
    data={}
    for name in ['train','dev']:
        m=read(RUN/(name+'_rois')/'meta.json')
        data[name]=report(m['images'],m['independent_gt'],m['candidates'],m['pairs'])
    data['new240']=report(len(rows),*[sum(r[k] for r in rows) for k in ['cars','crops','matched']])
    assert data['new240']['crops']==3826 and data['new240']['cars']==2265
    save(OUT/'coverage.json',dict(**data,script=sha(Path(__file__)),table_sha=sha(OUT/'coverage.csv'),
        scope='Diagnostic only. Actual train/dev caches and a count-only replay of the train pairing rule on the frozen B384 predictions, after all ablation outputs were fixed. Mask IoU >=0.30 and one-to-one. Unpaired can include duplicates, poor masks, ignored groups, or background. Not a false positive count. Not used to filter images or predictions.'))
    print(data)
if __name__=='__main__':main()
