"""GPU stage. Generate predictions from RGB images only. No labels or scoring in this process."""
from experiment import BASE,RUN,CACHE,HERE,OUT,save,read,table,verify,sha
from extra_plan import TIMING,COCO,SIZES,MULTI,confirm
from dataset import iid,Source,put,get
from filters import image_filter
from pathlib import Path
import sys,os,time,platform,gc,statistics
import cv2,numpy as np,torch
from PIL import Image
import pytorch_lightning as pl
from citycars_tools.speed import setup
from citycars_tools.fast import adjust_rgb
from citycars_refine.train_head import load_head
from citycars_refine.apply import fixed_detections
from citycars_lab.predict import load_arm,serialize
from rfdetr.datasets.coco import make_coco_transforms_square_div_64
from rfdetr.utilities.tensors import NestedTensor
from rfdetr.assets.coco_classes import COCO_CLASSES

def path(k,i):
    return CACHE/k/f'{i:03d}.json.gz'
def package(p):
    return dict(plan=sha(OUT/'plan.json'),protocol=sha(OUT/'practical.json'),det=sha(Path(__file__)),filter=sha(HERE/'filters.py'),
        data=sha(HERE/'dataset.py'),count=len(p['files']),torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
        py=platform.python_version(),cv=cv2.__version__,np=np.__version__)
def launch():
    p=verify()
    confirm()
    assert torch.cuda.is_bf16_supported()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    return p
def transform(size):
    return make_coco_transforms_square_div_64('val',size,scale_jitter=False)
def application(raw,im,head,method):
    if method.startswith('B'):return 0
    rgb=np.asarray(im)
    if method.startswith('Guided'):
        return image_filter(raw,rgb)
    if method.startswith('Gate'):
        # Only gate the view used by the cropper. Preserve original labels, boxes, scores and unselected masks.
        skip=raw['scores'].float()<.40
        raw=dict(raw,labels=torch.where(skip,torch.full_like(raw['labels'],-1),raw['labels']))
    else:assert method.startswith('RGB')
    return adjust_rgb(raw,rgb,head,'rgb')
def clone(base):
    return dict(base,masks=base['masks'].clone())
def pack(raw,i,label=0):
    return serialize(raw,iid(i),label,(1024,2048))
@torch.inference_mode()
def detector_predictions():
    p=launch()
    det,head,tag=setup()
    assert tag=='RGB42'
    trans={s:transform(s) for s in SIZES}
    meta=dict(package(p),weights=det.digest,head=sha(RUN/tag/'head.pt'))
    rows=[]
    with Source() as source:
        for i,f in enumerate(p['files']):
            dest=path('base',i)
            if not dest.exists():
                img=source.image(f)
                rawrows,counts={},{}
                for size in SIZES:
                    base=f'B{size}'
                    det.transform=trans[size]
                    assert tuple(det.tensor(img).shape)==(1,3,size,size)
                    raw=det.raw(img)
                    rawrows[base]=pack(raw,i)
                    counts[base]=0
                    for key in TIMING:
                        if key.startswith('B') or int(key[-3:])!=size:continue
                        current=clone(raw)
                        counts[key]=application(current,img,head,key)
                        rawrows[key]=pack(current,i)
                        fixed_detections(rawrows[base],rawrows[key])
                        del current
                    del raw
                assert counts['RGB384']==counts['Guided384'] and set(rawrows)==set(TIMING)
                for size in [384,672]:
                    b,g,r=[rawrows[f'{a}{size}'] for a in ['B','Gate','RGB']]
                    assert counts[f'Gate{size}']<=counts[f'RGB{size}']
                    for x,y,z in zip(b,g,r,strict=True):
                        if x['score']<.4:assert y==x
                        if x['score']<.2:assert z==x
                put(dest,dict(meta=meta,filename=f,iid=iid(i),rows=rawrows,counts=counts))
            current=get(dest)
            assert current['meta']==meta and current['filename']==f and current['iid']==iid(i)
            rows.append(dict(iid=iid(i),f=f,sha=sha(dest),**current['counts']))
            del current
            if (i+1)%20==0:print('native predictions',i+1,flush=True)
    table(OUT/'detector_audit.csv',rows)
    save(OUT/'detector_meta.json',dict(meta,table_sha=sha(OUT/'detector_audit.csv')))
    print('DETECTOR OK',len(rows),flush=True)

@torch.inference_mode()
def transfer():
    p=launch()
    pl.seed_everything(42,workers=True)
    assert all(COCO_CLASSES[k]==word for k,word in COCO.items())
    temp=CACHE/'multi'
    temp.mkdir(parents=True,exist_ok=True)
    # Load the original 90-label COCO head, not the single-class car checkpoint.
    module,weights=load_arm('A',temp,{})
    module.eval().cuda()
    head,inf=load_head(RUN/'RGB42',torch.device('cuda'))
    assert inf['mode']=='rgb'
    meta=dict(package(p),weights=weights,head=inf['best_sha256'])
    tr=transform(384)
    rows=[]
    with Source() as source:
        for i,f in enumerate(p['files']):
            dest=path('multi',i)
            if not dest.exists():
                img=source.image(f)
                x=tr(img,None)[0][None].cuda()
                assert tuple(x.shape)==(1,3,384,384)
                nt=NestedTensor(x,torch.zeros((1,384,384),dtype=torch.bool,device='cuda'))
                sz=torch.tensor([[img.height,img.width]],device='cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    outputs=module.model(nt)
                    assert tuple(outputs['pred_masks'].shape[-2:])==(96,96)
                    raw=module.postprocess(outputs,sz)[0]
                del outputs
                label=raw['labels']
                before={name:pack(raw,i,k) for k,name in COCO.items()}
                counts={}
                for g,ids in enumerate(MULTI):
                    eligible=torch.isin(label,torch.tensor(ids,device=label.device))
                    eligible_view=dict(raw,labels=(~eligible).long())
                    counts[f'block{g}']=adjust_rgb(eligible_view,np.asarray(img),head,'rgb')
                after={name:pack(raw,i,k) for k,name in COCO.items()}
                for nm in COCO.values():
                    fixed_detections(before[nm],after[nm])
                    assert all(b['score']>=.2 or b==c for b,c in zip(before[nm],after[nm]))
                    counts[nm]=sum(b!=c for b,c in zip(before[nm],after[nm]))
                put(dest,dict(meta=meta,filename=f,iid=iid(i),A=before,Refined=after,counts=counts))
                del raw,eligible_view,x,nt
            current=get(dest)
            assert current['meta']==meta and current['filename']==f
            rows.append(dict(iid=iid(i),f=f,sha=sha(dest),**current['counts']))
            if (i+1)%40==0:print('transfer',i+1,flush=True)
    table(OUT/'transfer_audit.csv',rows)
    save(OUT/'transfer_meta.json',dict(meta,table_sha=sha(OUT/'transfer_audit.csv')))
    print('TRANSFER OK',len(rows),flush=True)

@torch.inference_mode()
def timing():
    p=launch()
    det,head,tag=setup()
    assert tag=='RGB42'
    trans={s:transform(s) for s in SIZES}
    meta=dict(package(p),weights=det.digest,head=sha(RUN/tag/'head.pt'))
    def once(pic,key):
        det.transform=trans[int(key[-3:])]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        raw=det.raw(pic)
        n=application(raw,pic,head,key)
        torch.cuda.synchronize()
        millis=1000*(time.perf_counter()-start)
        peak=torch.cuda.max_memory_allocated()/2**20
        del raw
        return dict(method=key,ms=millis,count=n,peak_MiB=peak)
    with Image.open(next((BASE/'data/citycars_main/valid').glob('*leftImg8bit.png'))) as im:
        pic=im.convert('RGB')
    for _ in range(3):
        for arm in TIMING:once(pic,arm)
    rows=[]
    expected={}
    for i in range(32):
        rec=get(path('base',i))
        assert rec['meta']==meta and rec['filename']==p['files'][i]
        expected[i]=rec['counts']
    with Source() as source:
        # Cache the exact same first 32 already decoded images for all repetitions.
        pics=[source.image(f) for f in p['files'][:32]]
        for rep in range(8):
            for i,pic in enumerate(pics):
                j=(rep+i)%len(TIMING)
                order=TIMING[j:]+TIMING[:j]
                if i%2:order=order[::-1]
                for pos,name in enumerate(order):
                    sample=once(pic,name)
                    assert sample['count']==expected[i][name]
                    rows.append(dict(frame=iid(i),repetition=rep+1,position=pos+1,**sample))
            print('timing',rep+1,flush=True)
    assert len(rows)==32*8*8
    for name in TIMING:
        for i in range(32):
            assert sorted(r['position'] for r in rows if r['method']==name and r['frame']==iid(i))==list(range(1,9))
    table(OUT/'timing.csv',rows)
    save(OUT/'timing_meta.json',dict(meta,table_sha=sha(OUT/'timing.csv'),protocol_detail=confirm()['schedule']))
    print('TIMING OK',len(rows),flush=True)
if __name__=='__main__':
    calls={'detect':detector_predictions,'transfer':transfer,'timing':timing}
    for key in sys.argv[1:]:
        calls[key]()
        gc.collect()
        torch.cuda.empty_cache()
