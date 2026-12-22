"""Run a real single-image A vs A+car-only refinement example in the RF-DETR course environment.

Pass --image PATH for your own picture, or omit it to use the first local development image.
The output directory must be new. No image or prediction is uploaded.
"""
from pathlib import Path
import os,sys,json,csv,argparse,hashlib
ROOT=Path(os.getenv('RFDETR_PROJECT','./03_工程源码'))
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',NO_ALBUMENTATIONS_UPDATE='1')
import cv2,numpy as np,torch
from PIL import Image
import pytorch_lightning as pl
from citycars_lab.predict import load_arm
from citycars_refine.train_head import load_head
from rfdetr.datasets.coco import make_coco_transforms_square_div_64
from rfdetr.utilities.tensors import NestedTensor
from rfdetr.assets.coco_classes import COCO_CLASSES
from car_guard import refine_cars
class GuardedCOCO:
    def __init__(self,work):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('The replay profile needs a CUDA device with BF16 support.')
        pl.seed_everything(42,workers=True)
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark=False
        torch.set_float32_matmul_precision('high')
        self.module,self.info=load_arm('A',work,{})
        self.module.eval().cuda()
        self.head,self.details=load_head(ROOT/'runs/citycars_1218/RGB42',torch.device('cuda'))
        self.label=self.info['car_label']
        if COCO_CLASSES[self.label]!='car' or self.details['mode']!='rgb':raise ValueError('Invalid detector or head')
        self.tr=make_coco_transforms_square_div_64('val',384,scale_jitter=False)
    @torch.inference_mode()
    def raw(self,pic):
        t=self.tr(pic,None)[0][None].to('cuda')
        nt=NestedTensor(t,torch.zeros((1,384,384),dtype=torch.bool,device='cuda'))
        hw=torch.tensor([[pic.height,pic.width]],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.module.postprocess(self.module.model(nt),hw)[0]
    @torch.inference_mode()
    def apply(self,raw,pic):
        return refine_cars(raw,np.asarray(pic),self.head,car_label=self.label)
@torch.inference_mode()
def demo(photo,out):
    if not photo:photo=next(iter(sorted((ROOT/'data/citycars_main/valid').glob('*_leftImg8bit.png'))),None)
    if not photo or not photo.is_file():raise FileNotFoundError('Provide a local street scene with --image')
    with Image.open(photo) as im:pic=im.convert('RGB')
    out.mkdir(exist_ok=False,parents=True)
    model=GuardedCOCO(out)
    base=model.raw(pic)
    after={k:v.clone() for k,v in base.items()}
    count=model.apply(after,pic)
    if any(not torch.equal(v,after[k]) for k,v in base.items() if k!='masks'):raise ValueError('Metadata changed')
    labels=base['labels'].tolist()
    changes=torch.cat([(a!=b).flatten(1).sum(1) for a,b in zip(base['masks'].split(8),after['masks'].split(8))]).tolist()
    rows=[]
    for i,(label,diff) in enumerate(zip(labels,changes,strict=True)):
        if label!=model.label and diff:raise ValueError('A non-car mask changed')
        rows.append(dict(index=i,label=label,name=COCO_CLASSES.get(label,'unmapped'),score=float(base['scores'][i]),
                  changed_pixels=diff,box_xyxy=json.dumps(base['boxes'][i].tolist())))
    with (out/'objects.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    proof=dict(filename=photo.name,width=pic.width,height=pic.height,model=model.info,head_sha=model.details['best_sha256'],
         candidates=len(rows),car_processed=count,changed_car=sum(v>0 for v in changes),
         noncar=sum(n!=model.label for n in labels),noncar_changed=0,all_labels_scores_boxes_equal=True,
         note='Individual candidate masks are checked before visualization, not classification correctness or AP.')
    (out/'check.json').write_text(json.dumps(proof,indent=2,ensure_ascii=False),'utf8')
    print(json.dumps(proof,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    demo(args.image,args.out)
