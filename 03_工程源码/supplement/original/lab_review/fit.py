"""Reuse the project's exact training loop in a process-local context. Never write in the project."""
from experiment import HERE,BASE,RUN,OUT,CACHE,TRIALS,SEEDS,inputs,read,save,verify,sha
import sys,json,contextlib,functools
from unittest.mock import patch
import numpy as np,cv2,torch
from torch.nn import functional as F
from PIL import Image
from citycars_refine import train_head as recipe,patches,plans,head,roi
def equal_loss(logits,truth):
    # Change the edge weight in the original BCE term only.
    z=logits.float()
    t=truth.float()
    ce=F.binary_cross_entropy_with_logits(z,t,reduction='none').mean((1,2))
    p=z.sigmoid()
    dice=1.-(2.*(p*t).sum((1,2))+1)/((p+t).sum((1,2))+1)
    return (ce+dice).mean()
@functools.lru_cache(maxsize=1)
def transform():
    from rfdetr.datasets.coco import make_coco_transforms_square_div_64
    return make_coco_transforms_square_div_64('val',384,scale_jitter=False)
def low_photo(pic):
    t=transform()(pic,None)[0]
    assert tuple(t.shape)==(3,384,384)
    std=np.asarray([.229,.224,.225],np.float32)
    mean=np.asarray([.485,.456,.406],np.float32)
    rgbf=t.permute(1,2,0).cpu().numpy()*std+mean
    a=np.rint(rgbf*255).clip(0,255).astype(np.uint8)
    assert np.max(np.abs(a.astype(np.float32)/255-rgbf))<1e-5
    return cv2.resize(a,pic.size,interpolation=cv2.INTER_LINEAR)
def low_pack(folder,split):
    original,meta=patches.load(folder,split)
    out=CACHE/(split+'_low.npy')
    record=OUT/('low_'+split+'.json')
    if out.exists() and record.exists():
        check=read(record)
        assert check['sha']==sha(out) and check['pairs']==meta['pairs_sha256'] and check['original']==meta['patches_sha256']
        a=np.load(out,mmap_mode='r')
    else:
        CACHE.mkdir(exist_ok=True)
        home,ann=patches.dataset(split)
        paths={i['id']:home/i['file_name'] for i in ann['images']}
        pairs=[json.loads(s) for s in (folder/'pairs.jsonl').read_text('utf8').splitlines()]
        assert len(pairs)==len(original)
        a=np.empty((len(original),128,128,3),np.uint8)
        last=None
        used=set()
        error=0.
        for i,pair in enumerate(pairs):
            j=pair['image_id']
            if j!=last:
                last=j
                used.add(j)
                with Image.open(paths[j]) as im:pic=im.convert('RGB')
                rgb=np.asarray(pic)
                low=low_photo(pic)
            box=pair['roi']
            ref=roi.resized(rgb,box)
            if not np.array_equal(ref,original[i,:,:,:3]):raise ValueError(f'Pair alignment mismatch {i}')
            a[i]=roi.resized(low,box)
            error+=np.abs(ref.astype(np.float32)-a[i]).mean().item()
        np.save(out,a)
        check=dict(split=split,sha=sha(out),pairs=meta['pairs_sha256'],original=meta['patches_sha256'],
                   exact_native_checks=len(a),source_images=len(used),mean_abs_rgb_difference=error/len(a))
        save(record,check)
        print(check,flush=True)
    data=np.array(original)
    data[...,:3]=a
    assert np.array_equal(data[...,3:],original[...,3:])
    return data,dict(meta,low_rgb=check)
def rows(p):return [json.loads(s) for s in (p/'history.jsonl').read_text('utf8').splitlines()]
def audit(arm,s,folder):
    ref=RUN/f'RGB{s}'
    m=read(folder/'head.json')
    old=read(ref/'head.json')
    assert m['completed'] and m['mode']==arm and m['best_sha256']==sha(folder/'head.pt')
    assert sha(folder/'history.jsonl')==m['history_sha256']
    assert m['best_epoch']==max(rows(folder),key=lambda r:r['dev_iou'])['epoch']
    fields=['params','initial','seed','epochs','batch','train_examples','dev_examples','selection','steps','train_script','code']
    for f in fields:
        if m[f]!=old[f]:raise ValueError(f'Incomparable field {f}')
    for split in ['train','valid']:
        assert all(m[split][f]==old[split][f] for f in ('pairs_sha256','patches_sha256','weights_sha256'))
    c=lambda p:[(r['epoch'],r['lr'],r['step'],r['order_aug_sha256']) for r in rows(p)]
    assert c(ref)==c(folder) and len(c(ref))==24
    return dict(arm=arm,seed=s,new_weights=m['best_sha256'],best_epoch=m['best_epoch'],dev_iou=m['replay'],
                initial=m['initial'],same_order_and_flips=24,steps=m['steps'],seconds=m['seconds'],
                history=m['history_sha256'],plan=sha(OUT/'plan.json'))
def fit(arm,s):
    assert arm in TRIALS and s in SEEDS
    name=f'{arm}{s}'
    result=OUT/'fits'/name
    # No edits to train_head.py; use the existing loop and selection rule for all arms.
    if not (result/'head.json').exists():
        options=dict(inputs=inputs,VARIANTS=tuple(TRIALS),fresh=lambda key:plans.fresh(key,OUT/'fits'),
                     objective=equal_loss if arm=='Equal' else head.objective,
                     load=low_pack if arm=='Low' else patches.load)
        with patch.multiple(recipe,**options):
            recipe.train(arm,name,seed=s)
    check=audit(arm,s,result)
    save(result/'comparison.json',check)
    print('AUDITED',check,flush=True)
if __name__=='__main__':
    verify()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if 'low_prep' in sys.argv:
        for folder,sp in [('train_rois','train'),('dev_rois','valid')]:low_pack(RUN/folder,sp)
    else:
        for s in SEEDS:
            for arm in TRIALS:
                if len(sys.argv)==1 or arm in sys.argv[1:]:fit(arm,s)
