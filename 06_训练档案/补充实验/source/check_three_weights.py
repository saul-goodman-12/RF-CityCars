"""Confirm which tensors are used by the evaluation-only model."""
from three_class_check import *
from citycars_lab.models import WEIGHTS

@torch.inference_mode()
def check(dest):
    torch.set_num_threads(2)
    pl.seed_everything(42,workers=True)
    context=json.loads((dest/'setup.json').read_text(encoding='utf8'))
    module,info=load_arm('A',dest,{})
    assert info==context['detector']
    module.eval()
    source=torch.load(WEIGHTS,map_location='cpu',weights_only=True)['model']
    deployed=module.model.state_dict()
    unmatched=sorted(set(deployed)-set(source))
    unused=sorted(set(source)-set(deployed))
    offsets={}
    bad=[]
    for k,t in deployed.items():
        if k not in source:continue
        s=source[k]
        if s.shape!=t.shape:
            offsets[k]=[list(s.shape),list(t.shape)]
            s=s[:len(t)]
        if not torch.equal(s.cpu(),t.cpu()):bad.append(k)
    assert unmatched==['_kp_active_mask'] and not module.model.use_grouppose_keypoints
    assert not set(unmatched).intersection(dict(module.model.named_parameters()))
    assert all(k in source for k in dict(module.model.named_parameters()))
    local_buffers = {k:list(deployed[k].shape) for k in unmatched}
    assert not bad and len(unused)==144
    assert set(offsets)=={'query_feat.weight','refpoint_embed.weight'}
    assert all(k.startswith('transformer.enc_') and 1<=int(k.split('.')[2])<=12 for k in unused)
    result=dict(matched=len(deployed)-len(unmatched),local_non_param_buffers=local_buffers,changed=bad,unused=unused,first_rows=offsets,
                source=info,eval_only=not module.training)
    save(dest/'weights.json',result)
    print('Check',len(deployed),unmatched,bad[:10],len(unused),offsets,flush=True)
    print(unused[:4],unused[-4:])
if __name__=='__main__':check(Path(sys.argv[1]))
