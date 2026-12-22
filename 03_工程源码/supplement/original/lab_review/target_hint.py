"""Exploratory diagnostic motivated by BPR Table 2. Only candidate crops already fixed by B384.
For each target, isolate all OTHER independently annotated car pixels in the crop.
Measure the share the prediction wrongly claims and the share of target pixels retained.
Detection matches are frozen before evaluating any refined mask. No new model selection.
"""
from experiment import CACHE, OUT, read, sha, save, table, SEEDS
from dataset import truth, get, iid
from collections import defaultdict
from pathlib import Path
from pycocotools import mask as mu
import csv, numpy as np
def csv_rows(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def intersect(a,b):
    return int(mu.area(mu.merge([a,b],intersect=True)))
def crop_mask(box,h=1024,w=2048):
    x,y,r,b=box
    assert 0<=x<r<=w and 0<=y<b<=h
    return mu.frPyObjects(np.array([[x,y,r-x,b-y]],dtype=np.float64),h,w)[0]
def counts(rect,target,others,predictions):
    total=int(mu.area(target))
    obs=int(intersect(rect,target))
    assert total>0
    if others:
        residual=mu.merge([rect,mu.merge(others)],intersect=True)
        amount=int(mu.area(residual))
        assert intersect(target,residual)==0
    else:amount=0
    row=dict(target=total,in_crop=obs,other=amount)
    for key,seg in predictions.items():
        area=int(mu.area(seg))
        assert intersect(rect,seg)==area
        hit=intersect(target,seg)
        stray=intersect(residual,seg) if amount else 0
        assert 0<=stray<=amount and hit<=obs and hit+stray<=area
        row[key+'_tp']=hit
        row[key+'_other']=stray
        row[key+'_area']=area
        row[key+'_iou']=hit/(total+area-hit)
    return row
def summary(items,versions):
    # Denominators are fixed by GT & proposal boxes and shared between heads.
    counts=np.zeros((240,2+len(versions)*3),np.float64)
    for row in items:
        counts[row['image']-7001]+=np.array([row['target'],row['other']]+[
            row[tag+'_'+kind] for tag in versions for kind in ['tp','other','iou']])
    draws=np.random.default_rng(1218).integers(240,size=(1000,240))
    sizes=np.bincount([r['image']-7001 for r in items],minlength=240)
    n=np.r_[len(items),sizes[draws].sum(1)]
    data=np.vstack([counts.sum(0),counts[draws].sum(1)])
    assert (n>0).all() and (data[:,0]>0).all()
    valid_other=bool(data[0,1])
    if valid_other:assert (data[:,1]>0).all()
    stats={}
    pred={}
    for i,tag in enumerate(versions):
        j=2+3*i
        z=dict(mean_iou=100*data[:,j+2]/n,pooled_target_recall=100*data[:,j]/data[:,0])
        if valid_other:z['pooled_other_claimed']=100*data[:,j+1]/data[:,1]
        pred[tag]=z
        stats[tag]={k:float(v[0]) for k,v in z.items()}
    comparisons={}
    for a,b in [('RGB42','B384')]+[('Direct'+str(s),'Photo'+str(s)) for s in SEEDS]:
        dif={}
        for name,vec in pred[a].items():
            change=vec-pred[b][name]
            dif[name]=dict(diff=float(change[0]),interval=np.percentile(change[1:],[2.5,97.5]).tolist())
        comparisons[a+'-'+b]=dif
    return dict(targets=len(items),images=int((sizes>0).sum()),target_pixels=int(data[0,0]),other_pixels=int(data[0,1]),
                points=stats,differences=comparisons)
def main():
    doc,_=truth()
    gt=defaultdict(dict)
    for a in doc['annotations']:
        if not a['iscrowd']:gt[a['image_id']][a['id']]=a['segmentation']
    chosen=defaultdict(list)
    for r in csv_rows('crop_ceiling_new240.csv'):chosen[int(r['image'])].append(r)
    proof=csv_rows('ablations_audit.csv')
    assert sha(OUT/'ablations_audit.csv')==read(OUT/'ablations_meta.json')['table_sha']
    versions=['B384','RGB42']+[lab+str(s) for s in SEEDS for lab in ['Direct','Photo']]
    rows=[]
    for i,fp in enumerate(proof):
        path=CACHE/'ablation'/f'{i:03}.json.gz'
        assert sha(path)==fp['sha']
        rec=get(path)
        assert iid(i)==rec['iid']==doc['images'][i]['id']
        base=get(CACHE/'base'/f'{i:03}.json.gz')
        assert base['iid']==iid(i) and rec['filename']==base['filename']==fp['f']
        truth_here=gt[iid(i)]
        for obj in chosen[iid(i)]:
            k=int(obj['index'])
            target=int(obj['ann'])
            slot=rec['indices'].index(k)
            box=[int(obj[name]) for name in ('left','top','right','bottom')]
            assert rec['boxes'][slot]==box
            pred={'B384':base['rows']['B384'][k]['segmentation']}
            pred.update({tag:rec['updates'][tag][slot][0] for tag in versions[1:]})
            row=counts(crop_mask(box),truth_here[target],[a for j,a in truth_here.items() if j!=target],pred)
            assert row['target']==int(obj['pixels']) and row['target']-row['in_crop']==int(obj['outside'])
            assert abs(row['B384_iou']-float(obj['base']))<1.e-9 and abs(row['RGB42_iou']-float(obj['final']))<1.e-9
            rows.append(dict(image=iid(i),ann=target,index=k,**row))
    assert len(rows)==1347
    table(OUT/'target_hint.csv',rows)
    all_stats={key:summary([r for r in rows if fn(r)],versions) for key,fn in [
       ('with_other',lambda r:r['other']>0),('no_other',lambda r:r['other']==0),('all',lambda r:True)]}
    out=dict(scope='Exploratory, on fixed one-to-one box matches. Other=at least one pixel of any other non-crowd annotated car inside the native crop. Per-instance mean IoU and pooled counts of other-car inclusion, alongside true target retention. Counts are candidate-pixel decisions, not necessarily unique image pixels. Resample whole images 1000 times. Units percent or percentage points. Not the same as adjacency or AP. No causal interpretation of group differences.',
             script=sha(Path(__file__)),table_sha=sha(OUT/'target_hint.csv'),**all_stats)
    save(OUT/'target_hint.json',out)
    for key,st in all_stats.items():
        print(key,st['targets'],st['other_pixels'],st['points']['Photo42'],st['points']['Direct42'],st['differences']['Direct42-Photo42'])
if __name__=='__main__':main()
