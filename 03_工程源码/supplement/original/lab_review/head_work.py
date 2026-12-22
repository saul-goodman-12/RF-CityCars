"""Count dense forward-convolution multiply-accumulates per crop using live head module hooks.
This is an operation count, not wall-clock timing. Run on CPU, outside the GPU timings.
"""
from experiment import BASE,HERE,OUT,RUN,read,verify,sha,save,table
import torch,csv
from citycars_refine.head import Refinement
def main():
    verify()
    torch.set_num_threads(1)
    head=Refinement().cpu().eval()
    stats=[]
    def observe(key):
        def hook(module,x,y):
            assert y.size(0)==1 and module.dilation==(1,1) and module.groups==1
            k1,k2=module.kernel_size
            macs=int(y.numel()*module.in_channels*k1*k2/module.groups)
            stats.append(dict(layer=key,cin=module.in_channels,cout=module.out_channels,rows=y.size(2),cols=y.size(3),
                       kernel=k1,conv_weights=module.weight.numel(),macs=macs))
        return hook
    hooks=[v.register_forward_hook(observe(name)) for name,v in head.named_modules() if isinstance(v,torch.nn.Conv2d)]
    with torch.inference_mode():
        y=head(torch.zeros((1,9,128,128),dtype=torch.float32))
    for h in hooks:h.remove()
    assert tuple(y.shape)==(1,128,128) and torch.count_nonzero(y).item()==0
    p=sum(q.numel() for q in head.parameters() if q.requires_grad)
    assert p==228129==read(RUN/'RGB42/head.json')['params']
    m=sum(x['macs'] for x in stats)
    assert m==521666560 and len(stats)==15
    table(OUT/'conv_layers.csv',stats)
    assert sha(OUT/'detector_audit.csv')==read(OUT/'detector_meta.json')['table_sha']
    with (OUT/'detector_audit.csv').open(encoding='utf-8-sig') as f:examples=list(csv.DictReader(f))
    groups={}
    for key in ['RGB384','Gate384','RGB672','Gate672']:
        counts=[int(r[key]) for r in examples]
        groups[key]=dict(crops=sum(counts),mean=sum(counts)/len(counts),max=max(counts),mean_gmacs=sum(counts)*m/len(counts)/1.e9)
    result=dict(parameters=p,conv_layers=len(stats),conv_macs_per_crop=m,per_method=groups,
                table_sha=sha(OUT/'conv_layers.csv'),code=sha(HERE/'head_work.py'),source=sha(BASE/'citycars_refine/head.py'),
                scope='One dense 9 x 128 x 128 forward pass of Refinement, 1 MAC = multiply and accumulate. Includes zero channels and padded locations. Excludes detector, biases, GroupNorm, SiLU, resizing, masking, memory transfer and kernel optimizations. The zero initialized last layer has the same shapes as the trained network.')
    save(OUT/'conv_work.json',result)
    print(result)
if __name__=='__main__':main()
