"""Investigate a small masked-output difference when mixing car/noncar examples in one batch."""
from experiment import OUT,HERE,CACHE,RUN,read,table,save,sha
from dataset import get,iid,Source
from evaluate import validated_rows
from pycocotools import mask as mu
from pathlib import Path
import numpy as np,sys
def count_diffs():
    base=validated_rows('transfer')
    gated=validated_rows('guard')
    delta=[]
    frames=set()
    for i in range(240):
        path=CACHE/'multi'/f'{i:03}.json.gz'
        bpath=CACHE/'guard'/path.name
        assert sha(path)==base[i]['sha'] and sha(bpath)==gated[i]['sha']
        a,b=get(path),get(bpath)
        assert a['filename']==b['f']
        for j,(p,q) in enumerate(zip(a['Refined']['car'],b['after'],strict=True)):
            if p==q:continue
            assert p['score']==q['score'] and p['bbox']==q['bbox']
            m,n=(mu.decode(v['segmentation']) for v in (p,q))
            d=int(np.count_nonzero(m^n))
            assert d>0
            u=int(np.count_nonzero(m|n))
            delta.append(dict(idx=i,iid=iid(i),car_in_class=j,different_pixels=d,union=u,iou=1-d/u))
            frames.add(i)
    assert len(delta)==read(OUT/'guard_meta.json')['totals']['car_diff_from_joint']
    table(OUT/'batch_pixels.csv',delta)
    vals=[r['different_pixels'] for r in delta]
    summary=dict(images=len(frames),affected=len(delta),pixels=sum(vals),median=float(np.median(vals)),max=max(vals),
                  iou_mean=float(np.mean([r['iou'] for r in delta])),iou_min=float(min(r['iou'] for r in delta)))
    save(OUT/'batch_diffs.json',summary)
    print(summary)
    return sorted(frames)
def check_gpu(indices):
    from deploy import launch,load_arm,pl,load_head,torch,NestedTensor,transform,pack
    from citycars_tools.fast import compact
    from citycars_refine.head import inputs
    from citycars_refine.roi import paste
    from citycars_lab.encoding import pack_mask
    import cv2
    p=launch()
    pl.seed_everything(42,workers=True)
    module,w=load_arm('A',CACHE/'multi',{})
    module.eval().cuda()
    head,info=load_head(RUN/'RGB42',torch.device('cuda'))
    tr=transform(384)
    counts={term:dict(logits_differ=0,candidates=0,any_output_difference=0,changed_pixels=0,max_logit_difference=0.) for term in ['bf16','fp32']}
    def run(chunks,condition):
        patches=[p for _,_,p in chunks]
        data=torch.from_numpy(np.stack([p.features for p in patches])).to('cuda').permute(0,3,1,2)
        outs=[]
        for raw in data.split(32):
            z,_=inputs(raw,'rgb')
            # Use the normal BF16 setting on the production path and IEEE FP32 for the diagnostic.
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=(condition=='bf16')):
                outs.append(head(z.contiguous(memory_format=torch.channels_last)))
        return torch.cat(outs).cpu().numpy()
    with Source() as images,torch.inference_mode():
        for i in indices:
            im=images.image(p['files'][i])
            rgb=np.asarray(im)
            t=tr(im,None)[0][None].cuda()
            nt=NestedTensor(t,torch.zeros((1,384,384),dtype=torch.bool,device='cuda'))
            hw=torch.tensor([[im.height,im.width]],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                raw=module.postprocess(module.model(nt),hw)[0]
            lab=raw['labels']
            ac=compact(dict(raw,labels=(lab!=3).long()),rgb)
            joint=compact(dict(raw,labels=(~((lab==1)|(lab==2)|(lab==3))).long()),rgb)
            loc={k:j for j,(k,_,_) in enumerate(joint)}
            where={idx:j for j,idx in enumerate(torch.where(lab==3)[0].tolist())}
            prior=get(CACHE/'multi'/f'{i:03d}.json.gz')['Refined']['car']
            guard=get(CACHE/'guard'/f'{i:03d}.json.gz')['after']
            for idx,b,p1 in ac:
                idx2,b2,p2=joint[loc[idx]]
                assert b==b2 and idx==idx2 and np.array_equal(p1.mask,p2.mask) and np.array_equal(p1.features,p2.features)
            for mode in counts:
                c=counts[mode]
                old=torch.backends.cudnn.allow_tf32
                try:
                    if mode=='fp32':torch.backends.cudnn.allow_tf32=False
                    one=run(ac,mode)
                    many=run(joint,mode)
                finally:torch.backends.cudnn.allow_tf32=old
                for rank,(idx,b,patch) in enumerate(ac):
                    c['candidates']+=1
                    dz=np.abs(one[rank]-many[loc[idx]])
                    c['max_logit_difference']=max(c['max_logit_difference'],float(dz.max()))
                    c['logits_differ']+=int(dz.max()>0)
                    after=paste(patch,one[rank])
                    mixed=paste(patch,many[loc[idx]])
                    diff=int(np.count_nonzero(after!=mixed))
                    c['any_output_difference']+=int(diff>0)
                    c['changed_pixels']+=diff
                    if mode=='bf16':
                        x,y,r,bot=b
                        def native(obj):return mu.decode(obj[where[idx]]['segmentation'])[y:bot,x:r]
                        assert np.array_equal(after,native(guard)) and np.array_equal(mixed,native(prior))
            del raw,ac,joint
    result=dict(selected=[iid(i) for i in indices],results=counts,
           context='First affected frames in locked order. Pixel-identical 6-plane car cutouts, same weights. Change batch composition only. Not an estimate of overall performance or cross-machine reproducibility.')
    save(OUT/'batch_precision.json',result)
    print(result,flush=True)
if __name__=='__main__':
    affected=count_diffs()
    if '--gpu' in sys.argv:check_gpu(affected[:12])
