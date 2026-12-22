"""All reference and ablation heads evaluated on identical frozen predictions and exact crop indices."""
from experiment import BASE,RUN,OUT,CACHE,HERE,SEEDS,ALL,inputs,render,save,read,sha,verify,table
from extra_plan import confirm
from fit import audit,low_photo
from dataset import iid,get,put,Source
from citycars_refine.train_head import load_head
from citycars_refine.roi import candidates,resized
from citycars_refine.apply import fixed_detections
from citycars_lab.encoding import pack_mask
from pathlib import Path
import torch,cv2,numpy as np,csv
def prepare():
    refs={}
    records=[]
    for seed in SEEDS:
        for arm in ALL:
            label=f'{arm}{seed}'
            path=(RUN if arm in ('RGB','Shape') else OUT/'fits')/label
            rec=audit(arm.lower() if arm in ('RGB','Shape') else arm,seed,path)
            if arm not in ('RGB','Shape'):assert rec==read(path/'comparison.json')
            net,meta=load_head(path,torch.device('cuda'))
            assert meta['seed']==seed and meta['params']==228129 and meta['epochs']==24
            refs[label]=(arm,net)
            records.append(dict(label=label,**rec))
    table(OUT/'fit_audit.csv',records)
    return refs
def stack(patches,low):
    ft=np.stack([p.features for p in patches])
    photos=np.stack([resized(low,p.box) for p in patches])
    raw=torch.from_numpy(ft).to('cuda').permute(0,3,1,2)
    light=raw.clone()
    light[:,:3]=torch.from_numpy(photos).to('cuda').permute(0,3,1,2)
    return raw,light
@torch.inference_mode()
def predictions(refs,patches,low):
    if not patches:return {label:[] for label in refs}
    raw,light=stack(patches,low)
    by_arm={}
    for arm in ALL:
        by_arm[arm]=[]
        for batch in (light if arm=='Low' else raw).split(32):
            z,b=inputs(batch,arm)
            by_arm[arm].append(z.contiguous(memory_format=torch.channels_last))
    out={}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for label,(arm,net) in refs.items():
            out[label]=torch.cat([net(z) for z in by_arm[arm]],0)
    return {name:v.cpu().numpy() for name,v in out.items()}
def main():
    p=verify()
    confirm()
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    refs=prepare()
    assert len(refs)==24
    base=read(OUT/'detector_meta.json')
    assert base['table_sha']==sha(OUT/'detector_audit.csv')
    with (OUT/'detector_audit.csv').open(encoding='utf-8-sig') as f:source_rows=list(csv.DictReader(f))
    audit_rows=[]
    meta=dict(plan=sha(OUT/'plan.json'),code=sha(Path(__file__)),train=sha(OUT/'fit_audit.csv'),
            base=base['table_sha'],torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    with Source() as archive:
        for i,f in enumerate(p['files']):
            path=CACHE/'base'/f'{i:03}.json.gz'
            dest=CACHE/'ablation'/f'{i:03}.json.gz'
            assert sha(path)==source_rows[i]['sha'] and source_rows[i]['f']==f
            data=get(path)
            assert data['filename']==f and data['iid']==iid(i)
            before=data['rows']['B384']
            if not dest.exists():
                pic=archive.image(f)
                regions=candidates(np.asarray(pic),before)
                assert len(regions)==data['counts']['RGB384']
                for patch in regions:
                    np.testing.assert_array_equal(render(patch,np.zeros((128,128),np.float32),'RGB'),patch.mask)
                answers=predictions(refs,regions,low_photo(pic))
                updates={}
                for label,(arm,_) in refs.items():
                    items=list(before)
                    values=[]
                    for patch,delta in zip(regions,answers[label],strict=True):
                        seg,strip=pack_mask(render(patch,delta,arm))
                        items[patch.index]=dict(before[patch.index],segmentation=seg,inner_strip=strip)
                        values.append([seg,strip])
                    fixed_detections(before,items)
                    if label=='RGB42':
                        assert items==data['rows']['RGB384'],f'Non-identical production output on frame {i}'
                    updates[label]=values
                put(dest,dict(meta=meta,filename=f,iid=iid(i),indices=[r.index for r in regions],
                              boxes=[list(r.box) for r in regions],updates=updates))
                del regions,answers,updates,items
            reco=get(dest)
            count=len(reco['indices'])
            assert reco['meta']==meta and reco['filename']==f and reco['iid']==iid(i)
            assert count==len(set(reco['indices']))==int(source_rows[i]['RGB384'])
            assert set(reco['updates'])==set(refs) and all(len(u)==count for u in reco['updates'].values())
            audit_rows.append(dict(iid=iid(i),f=f,sha=sha(dest),all_predictions=len(before),refined=count,
                                  zero_identity=count,production_agreement=len(before)))
            if (i+1)%20==0:print('replayed',i+1,flush=True)
    table(OUT/'ablations_audit.csv',audit_rows)
    save(OUT/'ablations_meta.json',dict(meta,table_sha=sha(OUT/'ablations_audit.csv'),candidates=sum(r['refined'] for r in audit_rows),
            predictions=sum(r['all_predictions'] for r in audit_rows),matched_frames=240))
    print('ALL 24 HEADS COMPLETE',sum(r['refined'] for r in audit_rows),flush=True)
if __name__=='__main__':main()
