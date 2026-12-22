"""Frozen-box, native-grid diagnostic. Change quality conditioned on a supply of detected objects."""
from experiment import RUN,OUT,CACHE,save,read,table,sha
from collections import defaultdict
import numpy as np,cv2,json
from scipy.optimize import linear_sum_assignment
from pycocotools import mask as mu
from citycars_lab.subsets import decode
from citycars_refine.roi import _distance
cv2.setNumThreads(1)
def match(objects,pred,thr=.4):
    if not objects or not pred:return {}
    iou=mu.iou([d['bbox'] for d in pred],[a['bbox'] for a in objects],[0]*len(objects))
    ok=(iou>=.5)&np.asarray([d['score']>=thr for d in pred])[:,None]
    i,j=linear_sum_assignment(ok*(min(iou.shape)+1.+iou),maximize=True)
    return {int(y):int(x) for x,y in zip(i,j,strict=True) if ok[x,y]}
def main():
    proof=read(RUN/'final/results.json')
    ann=RUN/'confirm/_annotations.coco.json'
    files=[RUN/(k+'_confirm')/'predictions.jsonl' for k in ['B','RGB42']]
    assert sha(ann)==proof['annotations_sha256']
    assert [sha(f) for f in files]==[proof['metadata'][k]['predictions_sha256'] for k in ['B','RGB42']]
    doc=read(ann)
    gt=defaultdict(list)
    for a in doc['annotations']:
        if not a['iscrowd']:gt[a['image_id']].append(a)
    results=[]
    bands=np.zeros((4,5),np.int64)
    ids=[]
    with files[0].open(encoding='utf8') as fa,files[1].open(encoding='utf8') as fb:
        for im,row0,row1 in zip(doc['images'],map(json.loads,fa),map(json.loads,fb),strict=True):
            iid=im['id']
            assert iid==row0['image_id']==row1['image_id']
            ids.append(iid)
            a=gt[iid]
            u,v=row0['predictions'],row1['predictions']
            assert len(u)==len(v)
            assert all(all(x[k]==y[k] for k in ['bbox','category_id','score','image_id']) for x,y in zip(u,v))
            anchors=match(a,u)
            for i,j in anchors.items():
                t=decode(a[i])
                p=decode(u[j])
                q=decode(v[j])
                def iou(z):
                    inter=cv2.countNonZero(z&t)
                    return inter/(cv2.countNonZero(z)+int(a[i]['area'])-inter)
                b0,b1=iou(p),iou(q)
                x,y,w,h=cv2.boundingRect(p)
                note=dict(image=iid,ann=a[i]['id'],index=j,score=u[j]['score'],gt_pixels=int(a[i]['area']),
                    B_iou=b0,RGB_iou=b1,delta=b1-b0,eligible=int(min(w,h)>=3 and int(mu.area(u[j]['segmentation']))>=9),
                    add_right=0,add_wrong=0,remove_right=0,remove_wrong=0)
                results.append(note)
                if not note['eligible']:
                    assert np.array_equal(p,q)
                    continue
                dx,dy=max(7,round(.2*w)),max(7,round(.2*h))
                l,r=max(0,x-dx),min(p.shape[1],x+w+dx)
                top,bot=max(0,y-dy),min(p.shape[0],y+h+dy)
                z=np.s_[top:bot,l:r]
                a0,a1,t0=p[z],q[z],t[z]
                assert cv2.countNonZero(q)==cv2.countNonZero(a1)
                own=cv2.resize(a0*255,(128,128),interpolation=cv2.INTER_LINEAR)
                d=(_distance(own).astype(np.float32)-128)/8
                mag=np.maximum(np.abs(cv2.resize(d,(r-l,bot-top),interpolation=cv2.INTER_LINEAR)),.5)
                # Bin the exact skip magnitude multiplied by 4, in approximate resized-patch pixels.
                bins=np.digitize(mag,[2,4,8],right=True)
                bands[:,0]+=np.bincount(bins.ravel(),minlength=4)
                for k,(name,avoid) in enumerate([('add_right',(a1>a0)&(t0==1)),('add_wrong',(a1>a0)&(t0==0)),
                    ('remove_right',(a1<a0)&(t0==0)),('remove_wrong',(a1<a0)&(t0==1))],1):
                    tally=np.bincount(bins[avoid],minlength=4)
                    bands[:,k]+=tally
                    note[name]=int(tally.sum())
                assert sum(note[k] for k in ('add_right','add_wrong','remove_right','remove_wrong'))==int(cv2.countNonZero(a0^a1))
            if len(ids)%100==0:print(len(ids),len(results),flush=True)
    assert len(ids)==len(set(ids))==300
    table(OUT/'pixel_objects.csv',results)
    def stats(rows):
        calc=lambda k:sum(d[k] for d in rows)
        fixed=calc('add_right')+calc('remove_right')
        harmed=calc('add_wrong')+calc('remove_wrong')
        return dict(n=len(rows),eligible=calc('eligible'),images=len(set(d['image'] for d in rows)),
          better=sum(d['delta']>0 for d in rows),equal=sum(d['delta']==0 for d in rows),worse=sum(d['delta']<0 for d in rows),
          B_iou=calc('B_iou')/len(rows),RGB_iou=calc('RGB_iou')/len(rows),median_change=float(np.median([d['delta'] for d in rows])),
          pixels_fixed=fixed,pixels_harmed=harmed,correct_share=fixed/(fixed+harmed),
          add_fixed=calc('add_right'),remove_fixed=calc('remove_right'),add_wrong=calc('add_wrong'),remove_wrong=calc('remove_wrong'))
    records=dict(all=stats(results),source_sha=[sha(f) for f in files],objects=sum(len(v) for v in gt.values()),
        scope='Supplementary, same 300. One-to-one by fixed score>=.4, bbox IoU>=.5. Pixel events per instance, not unique scene pixels.',
        distance='Bins of 4*abs(native sign-restored skip) after 128 resize and interpolation. Not native image pixels or distance to GT.',
        bins=[])
    for label,(n,x,y,z,vv) in zip(['(0,2]','(2,4]','(4,8]','(8,infty)'],bands.tolist()):
        m=x+y+z+vv
        records['bins'].append(dict(skip_times4=label,available=n,moved=m,correct=x+z,incorrect=y+vv,
                     change_rate=m/n,correct_share=(x+z)/m if m else None))
    for label,lo,hi in [('small',0,1024),('medium',1024,9216),('large',9216,1e9)]:
        records[label]=stats([d for d in results if lo<=d['gt_pixels']<hi])
    assert sum(k['correct'] for k in records['bins'])==records['all']['pixels_fixed']
    assert sum(k['incorrect'] for k in records['bins'])==records['all']['pixels_harmed']
    # Resample all 300 frames with their matched objects together.
    by=defaultdict(list)
    for d in results:by[d['image']].append(d['delta'])
    idx=np.random.default_rng(1218).integers(300,size=(1000,300))
    counts=np.array([len(by[i]) for i in ids])
    total=np.array([sum(by[i]) for i in ids])
    change=total[idx].sum(1)/counts[idx].sum(1)
    records['paired_iou_interval']=np.percentile(change,[2.5,97.5]).tolist()
    save(OUT/'pixel_diagnostic.json',records)
    print(records['all'],records['bins'],flush=True)
if __name__=='__main__':main()
