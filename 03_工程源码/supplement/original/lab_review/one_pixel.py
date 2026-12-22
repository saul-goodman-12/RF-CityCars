"""Explain three real pixels of the 117x176 crop previously discussed. Replay the original full candidate batch."""
from experiment import RUN,OUT,read,save,sha,table
from citycars_refine.roi import candidates,paste
from citycars_refine.apply import corrections
from citycars_refine.head import inputs
from citycars_refine.train_head import load_head
from citycars_lab.subsets import decode
from PIL import Image
import cv2,numpy as np,torch,json
def explain():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    iid,k,gid=1167,8,2560
    positions=[(1475,385),(1439,501),(1466,407)]
    meta=read(RUN/'final/results.json')
    ann=RUN/'confirm/_annotations.coco.json'
    assert meta['annotations_sha256']==sha(ann)
    gt=read(ann)
    name=next(x['file_name'] for x in gt['images'] if x['id']==iid)
    obj=next(x for x in gt['annotations'] if x['id']==gid)
    assert obj['image_id']==iid
    target=decode(obj)
    values={}
    for tag in ('B','RGB42'):
        fp=RUN/(tag+'_confirm')/'predictions.jsonl'
        assert sha(fp)==meta['metadata'][tag]['predictions_sha256']
        with fp.open(encoding='utf8') as f:values[tag]=next(s for s in map(json.loads,f) if s['image_id']==iid)['predictions']
    with Image.open(RUN/'confirm'/name) as f:pic=np.asarray(f.convert('RGB'))
    patches=candidates(pic,values['B'])
    model,info=load_head(RUN/'RGB42',torch.device('cuda'))
    outputs=corrections(model,'rgb',patches)
    rank=next(i for i,p in enumerate(patches) if p.index==k)
    patch=patches[rank]
    before=patch.mask
    final=paste(patch,outputs[rank])
    assert np.array_equal(final,decode(values['RGB42'][k]))
    assert np.array_equal(before,paste(patch,np.zeros((128,128),np.float32)))
    x,y,r,b=patch.box
    w,h=r-x,b-y
    assert (x,y,r,b)==(1373,359,1490,535)
    assert cv2.boundingRect(before)==(1390,384,83,126)
    features,init=inputs(torch.from_numpy(patch.features).permute(2,0,1)[None],'rgb')
    assert features.shape==(1,9,128,128) and features[:,8].count_nonzero()==0
    a=cv2.resize(init[0].numpy(),(w,h))
    s=np.maximum(abs(a),.125)*np.where(before[y:b,x:r],1.,-1.).astype(np.float32)
    change=cv2.resize(outputs[rank],(w,h))
    assert np.array_equal((s+change)>0,final[y:b,x:r])
    rows=[]
    for px,py in positions:
        j,i=py-y,px-x
        u,v=int((i+.5)*128/w),int((j+.5)*128/h)
        color=patch.features[v,u,:3].astype(np.float32)
        mean=patch.features[v-3:v+4,u-3:u+4,:3].mean((0,1))
        np.testing.assert_allclose(features[0,3:6,v,u].numpy()*(255*.25),color-mean,atol=.0002)
        rows.append(dict(x=px,y=py,s=float(s[j,i]),correction=float(change[j,i]),out=float(s[j,i]+change[j,i]),
           before=int(before[py,px]),after=int(final[py,px]),truth=int(target[py,px]),
           nearest_u=u,nearest_v=v,RGB=color.astype(int).tolist(),local_RGB_mean=mean.tolist(),color_detail=(color-mean).tolist()))
    def stats(m):
        tp=int(np.count_nonzero(m&target))
        return dict(area=int(m.sum()),tp=tp,fp=int(m.sum())-tp,fn=int(target.sum())-tp,iou=tp/int(np.count_nonzero(m|target)))
    result=dict(image_id=iid,proposal_index=k,annotation=gid,crop=[x,y,r,b],width=w,height=h,ground_truth_pixels=int(target.sum()),
            B=stats(before),RGB42=stats(final),examples=rows,model_sha=info['best_sha256'],
            scope='Real image coordinates, x then y, zero-based. Examples chosen for pedagogy. RGB and mean values use a nearest grid location for illustration. Native scores are bilinear resamples.')
    save(OUT/'pixel_trace_1167.json',result)
    print(result['B'],result['RGB42'],[(round(p['s'],5),round(p['correction'],5),p['after'],p['truth']) for p in rows])
if __name__=='__main__':explain()
