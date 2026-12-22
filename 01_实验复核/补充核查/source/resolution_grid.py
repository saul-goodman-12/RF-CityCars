"""Inference-only sensitivity check on the 100 development frames. Does not change project files."""
from pathlib import Path
import csv, json, time, sys, os
from statistics import median
root=Path(os.environ.get("RFDETR_PROJECT",r"./03_工程源码"))
sys.path[:0]=[str(root),str(root/'src')]
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',NO_ALBUMENTATIONS_UPDATE='1')
import cv2
import numpy as np
import torch
from PIL import Image
from citycars_refine.plans import RUN, read, sha
from citycars_tools.speed import setup, adjust_rgb
from citycars_refine.benchmark import summarize
from citycars_refine.data import dataset, cache_rows
from citycars_refine.score import adjacency, prepare, evaluate_predictions
from citycars_lab.predict import serialize
from rfdetr.datasets.coco import make_coco_transforms_square_div_64

@torch.inference_mode()
def run(out,prior=None):
    out.mkdir(parents=True,exist_ok=False)
    def save(file,value):
        (out/file).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    cv2.setNumThreads(1)
    folder,doc=dataset('valid')
    detector,head,tag=setup()
    assert tag=='RGB42'
    base='B384'
    arms=[384,480,576,672,768,864,960]
    transforms={n:make_coco_transforms_square_div_64('val',n,scale_jitter=False) for n in arms}
    def rgb_photo(index):
        with Image.open(folder/doc['images'][index]['file_name']) as im:
            return im.convert('RGB')
    def forward(name,im):
        n=384 if name==tag else int(name[1:])
        detector.transform=transforms[n]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        raw=detector.raw(im)
        k=adjust_rgb(raw,np.asarray(im),head,'rgb') if name==tag else 0
        torch.cuda.synchronize()
        dt=(time.perf_counter()-start)*1000.
        return raw,{'name':name,'ms':dt,'refined':k,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20}
    # Calibration at the end of the dev split is disjoint from the timed first 50 frames.
    names=[f'B{n}' for n in arms]+[tag]
    calib={k:[] for k in names}
    seen={}
    def hook(model,args,output):
        got=tuple(output['pred_masks'].shape[-2:])
        assert got==(curr//4,curr//4), (curr,got)
        seen[curr]=got
    handle=detector.module.model.register_forward_hook(hook)
    for n in arms:
        curr=n
        pic=rgb_photo(90)
        detector.transform=transforms[n]
        assert tuple(detector.tensor(pic).shape)==(1,3,n,n)
        raw,t=forward(f'B{n}',pic)
        del raw
    handle.remove()
    print('Verified mask sizes:',seen,flush=True)
    for name in names:
        raw,t=forward(name,pic)
        del raw
    chosen=names.copy()
    info={'note':'Full inference-only sweep, development data. No retraining. Resize the entire image only, except RGB42 uses B384 followed by local correction.',
          'methods':chosen,'prior_results_sha':sha(prior/'accuracy.json') if prior else None,
          'source':sha(Path(__file__)),'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
          'base_sha':detector.digest,'head_sha':sha(RUN/tag/'head.pt'),'dev_annotation_sha':sha(folder/'_annotations.coco.json'),
          'mask_sizes':seen,'timing':'First 50 decoded dev frames, batch 1, 3 passes, rotating method order with CUDA synchronization. No reads, storage or evaluation timed.',
          'accuracy':'100 development frames, max 100 per image. Only evaluation input is resized, retaining original 384 fine-tuned weights.'}
    save('setup.json',info)
    print('Testing',chosen,flush=True)
    rows=[]
    for rep in range(3):
        for i,rec in enumerate(doc['images'][:50]):
            pic=rgb_photo(i)
            shift=(rep+i)%len(chosen)
            order=chosen[shift:]+chosen[:shift]
            if (i//4+rep)%2:order=order[::-1]
            for key in order:
                raw,t=forward(key,pic)
                del raw
                rows.append({'rep':rep+1,'image_id':rec['id'],**t})
        print('pass',rep+1,'complete',flush=True)
    tvals=summarize(rows,chosen)
    with (out/'timings.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    save('timing.json',tvals)
    print('timing:',tvals,flush=True)
    # Preserve the locked B384 and RGB42 prediction records. Validate both against fresh runs.
    allpred={}
    for name,cache in [(base,'B_valid'),(tag,'RGB42_valid')]:
        original=cache_rows(RUN/cache,'valid',doc)
        for index in [0,9,30,65,99]:
            pic=rgb_photo(index)
            raw,t=forward(name,pic)
            assert serialize(raw,doc['images'][index]['id'],0,(1024,2048))==original[index]['predictions']
            del raw
        allpred[name]=[p for r in original for p in r['predictions']]
    reused={}
    if prior:
        cfg=read(prior/'setup.json')
        for key in ('base_sha','head_sha','dev_annotation_sha','gpu','torch'):
            if cfg[key]!=info[key]:raise RuntimeError(key)
        cached=read(prior/'accuracy.json')
        for name in ('B480','B960'):
            if name in cached:
                assert cached[name]['all']['mask']['images']==100 and cached[name]['adjacent']['boundary']['images']==82
                reused[name]=cached[name]
    for name in chosen[1:-1]:
        if name in reused:continue
        records=[]
        for i,rec in enumerate(doc['images']):
            raw,t=forward(name,rgb_photo(i))
            records.extend(serialize(raw,rec['id'],0,(1024,2048)))
            del raw
            if (i+1)%25==0:print(name,i+1,'frames',flush=True)
        allpred[name]=records
    gt=prepare(doc)
    groups={'all':[x['id'] for x in doc['images']], 'adjacent':[r['image_id'] for r in adjacency(gt) if r['pairs']]}
    assert (len(groups['all']),len(groups['adjacent']))==(100,82)
    results={}
    original=read(RUN/'dev_42'/'results.json')['models']
    for key in chosen:
        if key in reused:m=reused[key]
        else:m,_=evaluate_predictions(gt,allpred[key],groups)
        if key in (base,tag):
            ref=original['B' if key==base else 'RGB']
            for k in ('box','mask','boundary'):
                for s in ('all','adjacent'):
                    assert abs(m[s][k]['AP']-ref[s][k]['AP'])<1e-9
        results[key]=m
        print(key,'box, mask, boundary, median, p95',*[round(v,4) for v in (100*m['all']['box']['AP'],100*m['all']['mask']['AP'],100*m['adjacent']['boundary']['AP'],tvals[key]['median_ms'],tvals[key]['p95_ms'])],flush=True)
    save('accuracy.json',results)
    with (out/'development.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        wr=csv.writer(fp)
        wr.writerow(['方法','框AP','掩膜AP','含相邻车图的边界AP','中位耗时ms','P95耗时ms','平均耗时ms'])
        for name,m in results.items():
            wr.writerow([name,100*m['all']['box']['AP'],100*m['all']['mask']['AP'],100*m['adjacent']['boundary']['AP'],*[tvals[name][k] for k in ('median_ms','p95_ms','mean_ms')]])
    print('DEV CHECK PASSED')
if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('grid_out'), Path(sys.argv[2]) if len(sys.argv)>2 else None)
