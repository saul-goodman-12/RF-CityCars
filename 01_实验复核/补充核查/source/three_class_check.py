"""Frozen-weight development study. Run in the project's offline Python environment."""
import csv, json, zipfile, sys, os, time, io, contextlib
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
ROOT = Path(os.getenv('RFDETR_PROJECT','./03_工程源码'))
LABELS = Path(os.getenv('CITYSCAPES_LABELS','./datasets/Cityscapes/gtFine_trainvaltest.zip'))
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',NO_ALBUMENTATIONS_UPDATE='1')
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import cv2, torch
import pytorch_lightning as pl
from citycars_lab.predict import load_arm
from citycars_refine.plans import RUN, sha
from citycars_refine.data import dataset
from citycars_refine.train_head import load_head
from citycars_tools.fast import adjust_rgb
from rfdetr.datasets.coco import make_coco_transforms_square_div_64
from rfdetr.utilities.tensors import NestedTensor
from rfdetr.assets.coco_classes import COCO_CLASSES

NAMES = {1:'person', 2:'bicycle', 3:'car'}
MAP = {24:1, 25:1, 33:2, 26:3}
METHODS = ['COCO384','COCO480','COCO384+RGB42']
def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def truth(doc):
    recs=[]
    n=Counter()
    # Check the raw conversion against the project's pre-existing car RLEs.
    cars=Counter()
    for a in doc['annotations']:
        r=mu.frPyObjects(a['segmentation'],1024,2048)
        cars[a['image_id'],a['iscrowd'],r['counts']]+=1
    with zipfile.ZipFile(LABELS) as f:
        lookup={Path(p).name:p for p in f.namelist() if 'gtFine/train/' in p and p.endswith('_gtFine_instanceIds.png')}
        for rec in doc['images']:
            fn=rec['file_name'].replace('_leftImg8bit.png','_gtFine_instanceIds.png')
            img=rec['id']
            with Image.open(io.BytesIO(f.read(lookup[fn]))) as im:
                a=np.array(im,dtype=np.int32)
            assert a.shape==(1024,2048)
            for v in np.flatnonzero(np.bincount(a.ravel())):
                v=int(v)
                group=int(v<1000)
                key=v if group else v//1000
                if key not in MAP: continue
                k=MAP[key]
                r=mu.encode(np.asfortranarray(a==v,dtype=np.uint8))
                if k==3: cars[img,group,r['counts']]-=1
                if not group:n[k]+=1
                recs.append(dict(id=len(recs)+1,image_id=img,category_id=k,segmentation=r,
                                 area=float(mu.area(r)),bbox=mu.toBbox(r).tolist(),iscrowd=group))
    assert all(x==0 for x in cars.values()) and all(n[i]>0 for i in NAMES)
    print('Raw labels OK, all car RLEs identical. Instances:',n,flush=True)
    coco=COCO()
    coco.dataset={'images':doc['images'],'annotations':recs,'categories':[dict(id=i,name=k) for i,k in NAMES.items()],'info':{}}
    coco.createIndex()
    return coco,n

def predict_rows(out,iid):
    lab=out['labels'].tolist()
    score=out['scores'].float().tolist()
    box=out['boxes'].float().tolist()
    assert len(lab)<=100 and tuple(out['masks'].shape)==(len(lab),1,1024,2048)
    rows=[]
    ids=[i for i,k in enumerate(lab) if k in NAMES]
    for s in range(0,len(ids),12):
        ii=ids[s:s+12]
        masks=out['masks'][ii,0].cpu().numpy()
        for i,m in zip(ii,masks):
            r=mu.encode(np.asfortranarray(m,dtype=np.uint8))
            x,y,x2,y2=box[i]
            rows.append(dict(image_id=iid,category_id=lab[i],score=score[i],bbox=[x,y,x2-x,y2-y],segmentation=r))
    return rows

def aps(gt,rows,kind):
    keep=('image_id','category_id','score','segmentation' if kind=='segm' else 'bbox')
    with contextlib.redirect_stdout(io.StringIO()):
        pred=gt.loadRes([{k:d[k] for k in keep} for d in rows])
        e=COCOeval(gt,pred,kind)
        e.params.catIds=sorted(NAMES)
        e.evaluate()
        e.accumulate()
        e.summarize()
    ans={}
    for i,k in enumerate(e.params.catIds):
        p=e.eval['precision'][:,:,i,0,-1]
        ans[k]=float(p[p>=0].mean()*100)
    assert abs(np.mean(list(ans.values()))-100*e.stats[0])<1e-7
    return ans

@torch.inference_mode()
def main(dest):
    dest.mkdir(exist_ok=False,parents=True)
    assert all(COCO_CLASSES[k]==v for k,v in NAMES.items())
    cv2.setNumThreads(1)
    pl.seed_everything(42,workers=True)
    folder,doc=dataset('valid')
    assert torch.cuda.is_bf16_supported()
    module,weights=load_arm('A',dest,{})
    module.eval().cuda()
    head,info=load_head(RUN/'RGB42',torch.device('cuda'))
    assert info['mode']=='rgb'
    tr={n:make_coco_transforms_square_div_64('val',n,scale_jitter=False) for n in [384,480]}
    def photo(rec):
        with Image.open(folder/rec['file_name']) as f:return f.convert('RGB')
    def infer(im,size):
        t=tr[size](im,None)[0][None].to('cuda')
        assert tuple(t.shape)==(1,3,size,size)
        nt=NestedTensor(t,torch.zeros((1,size,size),dtype=torch.bool,device='cuda'))
        hw=torch.tensor([[im.height,im.width]],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw=module.model(nt)
            assert tuple(raw['pred_masks'].shape[-2:])==(size//4,size//4)
            return module.postprocess(raw,hw)[0]
    def improve(raw,im):
        # Only mark the 3 categories as eligible in a temporary view for the car-only fast adapter.
        # No change to real labels, scores, boxes, order or head weights.
        lab=raw['labels']
        eligible=(lab==1)|(lab==2)|(lab==3)
        view=dict(raw,labels=(~eligible).long())
        return adjust_rgb(view,np.asarray(im),head,'rgb')
    setup=dict(categories=NAMES,source_to_target=MAP,methods=METHODS,split='development',frames=len(doc['images']),
               images=[x['id'] for x in doc['images']],detector=weights,head=info['best_sha256'],
               gpu=torch.cuda.get_device_name(),torch=torch.__version__,score='COCO AP 0.50:0.95, points, per class, group masks as crowd',
               timing='50 decoded images x 3 rounds, batch one, rotating method order, CUDA sync, no disk or metric encoding',
               adapter='RGB42 frozen, same 0.20 threshold and crop rules for COCO 1/2/3 only',
               source_sha=sha(Path(__file__)),gt_archive=sha(LABELS),original_gt=sha(folder/'_annotations.coco.json'))
    save(dest/'setup.json',setup)
    print('COCO model and RGB42 verified',flush=True)
    warm=photo(doc['images'][90])
    for size in (384,480):
        raw=infer(warm,size)
        print('warmup',size,Counter(raw['labels'].tolist()),flush=True)
        if size==384:improve(raw,warm)
        del raw
    gt,nt=truth(doc)
    rows={k:[] for k in METHODS}
    changed=Counter()
    for ix,rec in enumerate(doc['images']):
        im=photo(rec)
        raw=infer(im,384)
        base=predict_rows(raw,rec['id'])
        improve(raw,im)
        refined=predict_rows(raw,rec['id'])
        assert len(base)==len(refined)
        for p,q in zip(base,refined):
            assert all(p[k]==q[k] for k in ('score','category_id','bbox','image_id'))
            if p['segmentation']['counts']!=q['segmentation']['counts']:
                assert p['score']>=.20
                changed[p['category_id']]+=1
        rows[METHODS[0]].extend(base)
        rows[METHODS[2]].extend(refined)
        del raw
        rows[METHODS[1]].extend(predict_rows(infer(im,480),rec['id']))
        if (ix+1)%20==0:print('scoring',ix+1,flush=True)
    scores=[]
    for name,records in rows.items():
        mask=aps(gt,records,'segm')
        box=aps(gt,records,'bbox')
        for k,cat in NAMES.items():
            scores.append(dict(method=name,category=cat,instances=nt[k],mask_AP=mask[k],box_AP=box[k],
                               masks_changed=changed[k] if name==METHODS[2] else 0))
            print(scores[-1],flush=True)
    assert all(scores[i]['box_AP']==scores[i+6]['box_AP'] for i in range(3))
    table(dest/'scores.csv',scores)
    times=[]
    for rep in range(3):
        for ix,rec in enumerate(doc['images'][:50]):
            im=photo(rec)
            j=(rep+ix)%3
            order=METHODS[j:]+METHODS[:j]
            if ix%2:order=order[::-1]
            for name in order:
                torch.cuda.synchronize()
                start=time.perf_counter()
                raw=infer(im,480 if name==METHODS[1] else 384)
                cnt=improve(raw,im) if name==METHODS[2] else 0
                torch.cuda.synchronize()
                ms=1000*(time.perf_counter()-start)
                del raw
                times.append(dict(rep=rep+1,image=rec['id'],method=name,ms=ms,refined=cnt))
        print('timing pass',rep+1,flush=True)
    table(dest/'latency.csv',times)
    summary=[]
    for m in METHODS:
        t=[a['ms'] for a in times if a['method']==m]
        assert len(t)==150
        summary.append(dict(method=m,median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),
                            mean_ms=float(np.mean(t)),median_per_pass=[np.median(t[j:j+50]) for j in (0,50,100)]))
    save(dest/'latency.json',summary)
    print(summary,'OK',flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
