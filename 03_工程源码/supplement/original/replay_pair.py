"""Re-evaluate the primary pair from original images and full masks.
No old prediction cache, no local labels, no custom RLE, score code or refiner needed.
Pass --old and --new to point at the recorded state_dict files.
"""
from pathlib import Path
import os,sys,io,zipfile,argparse,json,hashlib,contextlib
HOME=Path(__file__).resolve().parent
REC=HOME/'records'
BASE=Path(os.getenv('RFDETR_PROJECT',HOME.parents[1]))
ARCHIVE=Path(os.getenv('CITYSCAPES_ZIPS',BASE/'datasets'/'Cityscapes'))
sys.path[:0]=[str(BASE),str(BASE/'src')]
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',NO_ALBUMENTATIONS_UPDATE='1')
import torch,numpy as np,cv2
from PIL import Image
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from citycars_lab.run import config
from citycars_lab.models import MAIN,WEIGHTS,WEIGHT_SHA
from rfdetr.config import RFDETRSegSmallConfig
from rfdetr.training import RFDETRModelModule
from rfdetr.datasets.coco import make_coco_transforms_square_div_64
from rfdetr.utilities.tensors import NestedTensor
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def paths(z,part):
    index={Path(item).name:item for item in z.namelist() if part in item and item.endswith('.png')}
    return index
def coco(images,anns):
    obj=COCO()
    obj.dataset={'images':images,'annotations':anns,'categories':[{'id':1,'name':'car'}],'info':{}}
    obj.createIndex()
    return obj
def labels(names):
    images,gt=[],[]
    with zipfile.ZipFile(ARCHIVE/'gtFine_trainvaltest.zip') as z:
        files=paths(z,'gtFine/train/')
        for i,name in enumerate(names):
            ix=9001+i
            images.append(dict(id=ix,height=1024,width=2048,file_name=name))
            key=name.replace('_leftImg8bit.png','_gtFine_instanceIds.png')
            with Image.open(io.BytesIO(z.read(files[key]))) as im:inst=np.array(im,dtype=np.int32)
            assert inst.shape==(1024,2048)
            for k in np.flatnonzero(np.bincount(inst.reshape(-1))):
                if k!=26 and k//1000!=26:continue
                mask=np.asfortranarray(inst==k,dtype=np.uint8)
                enc=mu.encode(mask)
                gt.append(dict(id=len(gt)+1,image_id=ix,category_id=1,segmentation=enc,
                        iscrowd=int(k==26),area=int(mask.sum()),bbox=mu.toBbox(enc).tolist()))
    assert len(images)==240 and sum(a['iscrowd']==0 for a in gt)==2214 and sum(a['iscrowd'] for a in gt)==81
    return images,gt
def make(path):
    # Construct the 672-input module explicitly, without the course Detector class.
    mc=RFDETRSegSmallConfig(num_classes=1,pretrain_weights=str(WEIGHTS),group_detr=1,
                           freeze_encoder=True,device='cuda',resolution=672,positional_encoding_size=32)
    train=config(MAIN,HOME,20,2,1e-5,42)
    m=RFDETRModelModule(mc,train,load_encoder_weights=False)
    m.model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True,mmap=True),strict=True)
    return m.eval().to('cuda')
def serialize(raw,iid,ann):
    keep=torch.where(raw['labels']==0)[0]
    scores=raw['scores'][keep].float().cpu().tolist()
    enc=[]
    for ix in keep.split(12):
        if not ix.numel():continue
        # Standard COCO full-frame RLE directly from the binary prediction.
        view=raw['masks'][ix,0].transpose(1,2).contiguous().cpu().numpy().view(np.uint8).T
        assert view.flags.f_contiguous and view.shape[:2]==(1024,2048)
        enc.extend(mu.encode(view))
    assert len(enc)==len(scores)
    for r,s in zip(enc,scores,strict=True):
        ann.append(dict(id=len(ann)+1,image_id=iid,category_id=1,segmentation=r,
                        iscrowd=0,area=int(mu.area(r)),score=float(s),bbox=mu.toBbox(r).tolist()))
@torch.inference_mode()
def predict(names,files):
    torch.cuda.set_per_process_memory_fraction(.45,0)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    nets={k:make(p) for k,p in files.items()}
    ann={k:[] for k in nets}
    transform=make_coco_transforms_square_div_64('val',672,scale_jitter=False)
    with zipfile.ZipFile(ARCHIVE/'leftImg8bit_trainvaltest.zip') as z:
        lookup=paths(z,'leftImg8bit/train/')
        for i,name in enumerate(names):
            with Image.open(io.BytesIO(z.read(lookup[name]))) as im:pic=im.convert('RGB')
            x=transform(pic,None)[0][None].to('cuda')
            assert x.shape==(1,3,672,672)
            data=NestedTensor(x,torch.zeros((1,672,672),dtype=torch.bool,device='cuda'))
            size=torch.tensor([[1024,2048]],device='cuda')
            for k,m in nets.items():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    results=m.postprocess(m.model(data),size)[0]
                serialize(results,9001+i,ann[k])
                del results
            if (i+1)%60==0:print('Replayed both states on',i+1,flush=True)
    return ann
def main():
    if not __debug__:raise ValueError('Run without -O')
    cli=argparse.ArgumentParser()
    cli.add_argument('--old',type=Path,default=BASE/'runs/citycars_1217/B42/best.pt')
    cli.add_argument('--new',type=Path,default=HOME/'fit672/best.pt')
    cli.add_argument('--record',action='store_true',help='For the owner study only. Add the numerical replay report.')
    args=cli.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    spec=read(REC/'protocol.json')
    version=read(REC/'fit_comparison.json')['versions']
    names=spec['new']['files']
    pair={'T384':args.old,'T672':args.new}
    assert sha(WEIGHTS)==WEIGHT_SHA
    assert sha(REC/'protocol.json')==(REC/'protocol.sha256').read_text('ascii').strip()
    for k,q in pair.items():assert sha(q)==version[k],f'Wrong weight for {k}'
    guesses=predict(names,pair)
    # No labels are accessed during prediction.
    images,truth=labels(names)
    saved=read(REC/'fresh_scores.json')
    rows={}
    for key,records in guesses.items():
        with contextlib.redirect_stdout(io.StringIO()):
            metric=COCOeval(coco(images,[dict(a) for a in truth]),coco(images,records),'segm')
            metric.evaluate()
            metric.accumulate()
            metric.summarize()
        ref=saved[key+'_672']
        rows[key]=dict(predictions=len(records),ap=100*float(metric.stats[0]),archived=100*ref['mask']['all']['AP'],
             difference=100*(float(metric.stats[0])-ref['mask']['all']['AP']),weight=version[key])
        print(key,rows[key])
    delta=rows['T672']['ap']-rows['T384']['ap']
    print('Independent mask AP difference',delta,'points')
    if args.record:
        assert all(abs(r['difference'])<1e-8 and r['predictions']==saved[k+'_672']['predictions'] for k,r in rows.items())
        (REC/'independent.json').write_text(json.dumps(dict(script=sha(Path(__file__)),protocol=sha(REC/'protocol.json'),
            result=rows,delta=delta,n=len(images),method='Native input 672 constructor. Two saved states, original RGB, direct pycocotools full-mask RLE and COCOeval, no earlier inference cache or refiner.'),indent=2),'utf8')
if __name__=='__main__':main()
