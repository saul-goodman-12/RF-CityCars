"""End-to-end test of a car-only intervention on the original multiclass COCO detector."""
from experiment import BASE,CACHE,OUT,HERE,RUN,read,save,table,sha
from deploy import launch,load_arm,pl,load_head,Source,transform,pack,clone,torch,NestedTensor,fixed_detections
from car_guard import refine_cars
from dataset import iid,put,get
from evaluate import validated_rows,datafile
import numpy as np
from pathlib import Path
@torch.inference_mode()
def validate():
    p=launch()
    pl.seed_everything(42,workers=True)
    original=read(OUT/'transfer_meta.json')
    checked=validated_rows('transfer')
    module,weights=load_arm('A',CACHE/'multi',{})
    module.eval().cuda()
    head,info=load_head(RUN/'RGB42',torch.device('cuda'))
    assert weights==original['weights'] and info['best_sha256']==original['head']
    assert weights['car_label']==3 and weights['model_sha256']==read(OUT/'weight_integrity.json')['coco']['model_sha']
    tr=transform(384)
    rows=[]
    proof=dict(plan=sha(OUT/'plan.json'),base=original['table_sha'],source=sha(Path(__file__)),guard=sha(HERE/'car_guard.py'))
    with Source() as archive:
        for i,f in enumerate(p['files']):
            path=CACHE/'multi'/f'{i:03d}.json.gz'
            assert checked[i]['sha']==sha(path)
            reference=get(path)
            assert reference['filename']==f
            output=CACHE/'guard'/path.name
            if not output.exists():
                im=archive.image(f)
                x=tr(im,None)[0][None].cuda()
                nt=NestedTensor(x,torch.zeros((1,384,384),dtype=torch.bool,device='cuda'))
                sz=torch.tensor([[im.height,im.width]],device='cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    raw=module.postprocess(module.model(nt),sz)[0]
                before=pack(raw,i,3)
                assert before==reference['A']['car']
                result={k:t.clone() for k,t in raw.items()}
                count=refine_cars(result,np.asarray(im),head,car_label=3)
                assert set(result)==set(raw)
                assert all(torch.equal(t,result[k]) for k,t in raw.items() if k!='masks')
                changed=torch.cat([(x!=y).flatten(1).any(1) for x,y in zip(raw['masks'].split(8),result['masks'].split(8))])
                other=raw['labels']!=3
                assert not bool((other&changed).any())
                assert not bool(((raw['scores'].float()<.2)&changed).any())
                after=pack(result,i,3)
                fixed_detections(before,after)
                note=dict(frame=iid(i),candidates=len(other),noncar=int(other.sum()),noncar_changed=int((other&changed).sum()),car=len(before),
                        car_processed=count,car_changed=int(changed.sum()),car_diff_from_joint=sum(b!=c for b,c in zip(after,reference['Refined']['car'],strict=True)))
                assert note['candidates']==note['noncar']+note['car'] and note['car_changed']<=count
                put(output,dict(proof=proof,f=f,after=after,counts=note))
                del result,raw,nt,x
            item=get(output)
            assert item['proof']==proof and item['f']==f
            rows.append(dict(**item['counts'],sha=sha(output)))
            if (i+1)%40==0:print('guard',i+1,flush=True)
    table(OUT/'guard_audit.csv',rows)
    totals={k:sum(r[k] for r in rows) for k in rows[0] if k not in ('sha','frame')}
    save(OUT/'guard_meta.json',dict(plan=sha(OUT/'plan.json'),proof=proof,totals=totals,frames=len(rows),frozen_detector=weights,
           table_sha=sha(OUT/'guard_audit.csv'),all_labels_scores_boxes_equal=True,
           condition='Scope: raw independent candidate masks of the unmodified A model with COCO label 3. Any subsequent cross-class filtering is outside this guarantee.'))
    print('VERIFIED GUARD',totals,flush=True)
if __name__=='__main__':validate()
