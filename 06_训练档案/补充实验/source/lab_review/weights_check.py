"""Offline integrity audit of the group trim warning and B42's pre/post training checkpoints."""
from experiment import BASE,RUN,CACHE,OUT,save,read,sha,verify
from citycars_lab.models import make_module,model_digest,WEIGHTS,MAIN,WEIGHT_SHA,verify_transfer
from citycars_lab.run import config
from rfdetr.models.weights import _filter_intentional_keys
import torch,pytorch_lightning as pl
from collections import Counter
import re
torch.set_num_threads(2)
def check():
    verify()
    temp=CACHE/'weights_check'
    temp.mkdir(exist_ok=True,parents=True)
    tc=config(MAIN,temp,20,2,1.e-5,42)
    assert sha(WEIGHTS)==WEIGHT_SHA
    src=torch.load(WEIGHTS,map_location='cpu',weights_only=True)['model']
    bdir=RUN.parent/'citycars_1217/B42'
    fitted=torch.load(bdir/'best.pt',weights_only=True,map_location='cpu')
    report={}
    for init in ['coco','car']:
        pl.seed_everything(42,workers=True)
        model=make_module(tc,init)
        s=model.model.state_dict()
        chk=model_digest(model.model)
        missing=sorted(set(s)-set(src))
        extra=sorted(set(src)-set(s))
        filtered=_filter_intentional_keys(extra)
        assert len(extra)==144 and len(filtered)==48
        fmt=r'transformer\.(enc_out_class_embed|enc_out_bbox_embed|enc_output|enc_output_norm)\.(\d+)\.'
        ids=[re.match(fmt,k) for k in extra]
        assert all(ids)
        drops=Counter(int(m.group(2)) for m in ids)
        assert drops=={j:12 for j in range(1,13)}
        assert all(re.match(r'transformer\.(enc_output|enc_output_norm)\.',k) for k in filtered)
        changed=[k for k in s if k in src and s[k].shape!=src[k].shape]
        common=[k for k in s if k in src and s[k].shape==src[k].shape]
        mismatch=[k for k in common if not torch.equal(s[k],src[k].to(s[k].dtype))]
        query=['query_feat.weight','refpoint_embed.weight']
        assert all(torch.equal(s[k],src[k][:100]) for k in query)
        record=dict(model_sha=chk,tensors=len(s),source_tensors=len(src),omitted=len(extra),extra_groups=dict(drops),
          residual_warning=len(filtered),warning_prefixes=dict(Counter(m.split('.')[1] for m in filtered)),new=missing,
          mismatched_equal_shapes=mismatch,common_shapes=len(common),resized=changed,queries100=True)
        print(init,record,flush=True)
        if init=='coco':
            assert not set(changed)-set(query)
        else:
            record['transferred']=verify_transfer(model)
            ref=read(bdir/'initial.json')
            assert chk==ref['model_sha256']==read(bdir/'run_summary.json')['initial_model_sha256'] and ref['step']==0
            assert sorted(record['transferred'])==sorted(ref['equal_rows'])
            result=model.model.load_state_dict(fitted,strict=True)
            assert not result.missing_keys and not result.unexpected_keys
            actual=model_digest(model.model)
            assert actual==read(RUN/'B_valid/meta.json')['model_sha256']==read(RUN/'B_confirm/meta.json')['model_sha256']
            record.update(strict_load=True,fitted_sha=sha(bdir/'best.pt'),fitted_model_sha=actual)
        report[init]=record
        del model
    save(OUT/'weight_integrity.json',report)
    print('CHECKED',flush=True)
if __name__=='__main__':check()
