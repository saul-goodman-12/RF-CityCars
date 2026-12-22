"""Confirm that using a common inference constructor reproduces the native 672 model at fixed weights.
Only development images enter these numerical tests.
"""
from design import REF,FIT,REC,read,save,sha,HERE
from inputs import SIZES,collect,checkpoint
from train_input import run,models,override_config
from infer import setup,use,model_digest,torch
from pathlib import Path
from PIL import Image
import copy
from unittest.mock import patch
from collections import Counter
@torch.inference_mode()
def main():
    paths,info=collect()
    det,head,trans=setup()
    alt=copy.copy(det)
    with patch.object(models,'RFDETRSegSmallConfig',override_config):
        tc=run.config(models.MAIN,FIT,20,2,1e-5,42)
        alt.module=models.make_module(tc,'legacy').eval().to(det.device)
    assert det.module.model_config.resolution==384 and alt.module.model_config.resolution==672
    assert alt.module.model_config.positional_encoding_size==det.module.model_config.positional_encoding_size==32
    sha1=use(det,'T672',paths['T672'])
    assert use(alt,'T672',paths['T672'])==sha1
    root=models.MAIN/'valid'
    doc=read(root/'_annotations.coco.json')
    alt.transform=trans[672]
    count=alt.check_equivalence(root,doc,3)
    assert count==3
    cases=[]
    for i in (0,23,92):
        name=doc['images'][i]['file_name']
        with Image.open(root/name) as image:photo=image.convert('RGB')
        for s in SIZES:
            det.transform=alt.transform=trans[s]
            x=det.raw(photo)
            y=alt.raw(photo)
            assert all(torch.equal(x[k],y[k]) for k in ('labels','boxes','scores','masks'))
            assert list(x['masks'].shape)==[100,1,1024,2048]
            cases.append(dict(image=name,side=s,candidates=100,equal=True))
            del x,y
    assert model_digest(det.module.model)==model_digest(alt.module.model)==sha1
    train={k:w.requires_grad for k,w in alt.module.model.named_parameters()}
    xx,yy=[checkpoint(k,paths[k]) for k in ['T384','T672']]
    counts=Counter()
    assert set(xx)==set(yy)
    for key in xx:
        part='trainable' if train.get(key) else ('frozen' if key in train else 'buffer')
        counts[part+'_count']+=1
        counts[part+'_different']+=int(not torch.equal(xx[key],yy[key]))
    assert counts['trainable_different']>0
    save(REC/'constructor_check.json',dict(data='development only',loader_match=count,
         weights=sha1,source=info['versions']['T672'],tests=cases,state_comparison=dict(counts),code=sha(Path(__file__)),
         note='Image-only raw outputs of 384-default and 672-default objects, each loaded strictly with the same trained 672 state. Compared labels, boxes, scores and all native masks exactly. Also checked RF-DETR predict_step with the actual 672 development loader.'))
    print('Validated development preprocessing:',count,'and full outputs:',len(cases),dict(counts))
if __name__=='__main__':main()
