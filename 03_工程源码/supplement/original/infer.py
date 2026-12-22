"""Evaluate same 384 Small architecture with 384- or 672-trained learned parameters.
Inference uses only RGB inputs, fixed weights and sample names. Complete labels enter in score_panel.py.
"""
from design import HERE,BASE,REF,FIT,LOCAL,OUT,REC,CACHE,read,save,sha,csvread,table,RUN
from inputs import KEYS,SOURCES,SIZES,ORIGINAL,checkpoint,collect,mapping
from dataset import Source,get,put
from panels import images,image_id,PANELS
from citycars_lab.predict import serialize
from citycars_lab.models import model_digest
from citycars_refine.apply import fixed_detections
from citycars_refine.predict import Detector
from citycars_refine.train_head import load_head
from citycars_tools.fast import adjust_rgb
from rfdetr.datasets.coco import make_coco_transforms_square_div_64
from pathlib import Path
import sys,os,torch,cv2,numpy as np
from collections import Counter
def setup():
    assert torch.cuda.is_bf16_supported()
    # Limit allocator reservation on this 6 GiB laptop, as in the bounded fit.
    torch.cuda.set_per_process_memory_fraction(0.45,0)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    model=Detector('B42')
    head,meta=load_head(RUN/'RGB42',torch.device('cuda'))
    assert meta['mode']=='rgb' and meta['best_sha256']==read(OUT/'detector_meta.json')['head']
    transforms={s:make_coco_transforms_square_div_64('val',s,scale_jitter=False) for s in SIZES}
    return model,head,transforms
def use(model,key,path):
    # No per-variant constructor randomness: every state is required to load fully.
    weights=checkpoint(key,path)
    result=model.module.model.load_state_dict(weights,strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    model.module.eval()
    return model_digest(model.module.model)
def one(model,head,transforms,photo,idx,key):
    """Full forward, plus frozen transfer arm at 672 only, with exactly the same candidate boxes."""
    sizes=SIZES if key in ('T384','T672') else (672,)
    rows={}
    n=None
    for size in sizes:
        model.transform=transforms[size]
        raw=model.raw(photo)
        assert tuple(raw['masks'].shape)==(100,1,1024,2048)
        lab=key+'_'+str(size)
        rows[lab]=serialize(raw,idx,0,(1024,2048))
        if size==672 and key in ('T384','T672'):
            n=adjust_rgb(raw,np.asarray(photo),head,'rgb')
            rows[lab+'R']=serialize(raw,idx,0,(1024,2048))
            fixed_detections(rows[lab],rows[lab+'R'])
        del raw
    assert set(rows)==set(mapping(key))
    return rows,n
def raw_path(panel,source,i):
    return LOCAL/'pred'/panel/source/f'{i:03d}.json.gz'
def identity(panel,i):
    return (images(panel)[i],image_id(panel,i))
def snapshot(panel,i):
    name,idx=identity(panel,i)
    return dict(filename=name,iid=idx)
def reuse(i,old):
    path=CACHE/'base'/f'{i:03d}.json.gz'
    assert sha(path)==old[i]['sha']
    item=get(path)
    assert item['filename']==old[i]['f']==images('prior')[i] and item['iid']==image_id('prior',i)
    assert item['meta']['weights']==sha_ref and item['meta']['head']==sha_head
    return {k:item['rows'][v] for k,v in ORIGINAL.items()},item['counts']['RGB672']
def old_manifest():
    assert sha(OUT/'detector_audit.csv')==read(OUT/'detector_meta.json')['table_sha']
    return csvread(OUT/'detector_audit.csv')
sha_ref=read(OUT/'detector_meta.json')['weights']
sha_head=read(OUT/'detector_meta.json')['head']
def lookup(panel,source,i,old):
    if source=='T384' and panel=='prior':return reuse(i,old)
    r=get(raw_path(panel,source,i))
    assert all(r[k]==v for k,v in snapshot(panel,i).items())
    return r['rows'],r['refined']
def tensor_proof(model,transforms,image,need_key):
    net=model.module.model
    observed=[]
    def verify_io(module,args,result):
        side=args[0].tensors.shape[-1]
        observed.append((side,int(result['pred_masks'].shape[-1])))
    check=net.register_forward_hook(verify_io)
    try:
        for size in SIZES:
            model.transform=transforms[size]
            r=model.raw(image)
            assert tuple(r['masks'].shape[-2:])==(1024,2048)
            del r
    finally:check.remove()
    assert observed==[(s,s//4) for s in SIZES]
    print(need_key,observed,flush=True)
    return observed
@torch.inference_mode()
def main(selected):
    paths,info=collect()
    model,head,trans=setup()
    old=old_manifest()
    assert model.digest==sha_ref
    source_audit={}
    done=[]
    # A changed fitting resolution has no inference-only parameter. Verify shape for every loaded state.
    tag=sha(Path(__file__))
    with Source() as data:
        probe=data.image(images('prior')[0])
        for key in SOURCES:
            if selected and key not in selected:continue
            net_sha=use(model,key,paths[key])
            geometry=tensor_proof(model,trans,probe,key)
            if key=='T384':
                assert net_sha==model.model_sha
                # Probe evenly spaced frames, comparing all serialized masks, boxes and confidence scores.
                for j in (0,1,19,137,239):
                    photo=data.image(images('prior')[j])
                    q,n=one(model,head,trans,photo,image_id('prior',j),key)
                    assert (q,n)==reuse(j,old)
                print('Exact replay of all 4 old predictions on five frames.',flush=True)
            book=dict(sha=info['versions'][key],model=net_sha,header=sha_head,plan=sha(REC/'protocol.json'),
                      source=key,code=tag)
            source_audit[key]=dict(**book,geometry=geometry)
            for panel in PANELS:
                ledger=[]
                files=images(panel)
                for i,name in enumerate(files):
                    if panel=='prior' and key=='T384':
                        rows,n=reuse(i,old)
                        filehash=old[i]['sha']
                    else:
                        fp=raw_path(panel,key,i)
                        if not fp.exists():
                            if key.startswith('E') and net_sha==source_audit.get('T672',{}).get('model'):
                                r,_=lookup(panel,'T672',i,old)
                                rows={key+'_672':r['T672_672']}
                                n=None
                            else:
                                rows,n=one(model,head,trans,data.image(name),image_id(panel,i),key)
                            put(fp,dict(meta=book,filename=name,iid=image_id(panel,i),rows=rows,refined=n))
                        r=get(fp)
                        assert r['meta']==book and r['filename']==name and r['iid']==image_id(panel,i)
                        rows,n=r['rows'],r['refined']
                        filehash=sha(fp)
                    assert set(rows)==set(mapping(key)) and all(len(g)<=100 for g in rows.values())
                    ledger.append(dict(panel=panel,item=i,iid=image_id(panel,i),filename=name,sha=filehash,
                              refined=n,**{k:len(v) for k,v in rows.items()}))
                    if (i+1)%60==0:print('predicted',key,panel,i+1,flush=True)
                table(REC/f'detect_{key}_{panel}.csv',ledger)
                source_audit[key][panel]=sha(REC/f'detect_{key}_{panel}.csv')
            assert model_digest(model.module.model)==net_sha
            save(REC/f'forward_{key}.json',source_audit[key])
            done.append(key)
            print('Finished and audited',key,flush=True)
    if not selected:assert done==list(SOURCES)
if __name__=='__main__':main(sys.argv[1:])
