"""Run the original Lightning recipe in an isolated work directory, changing only the input resolution.
No edits to the course source. No held-out data loaded by this program.
"""
from design import HERE,REF,FIT,REC,BASE,sha,check,history,save,read
from unittest.mock import patch
from pathlib import Path
import sys, json, time, shutil
import torch
from citycars_lab import run,models
from rfdetr.config import RFDETRSegSmallConfig
def override_config(**kwargs):
    assert kwargs['resolution']==384 and kwargs['freeze_encoder'] is True
    # Keep EXACT same positional parameters and checkpoint as 384, interpolate in forward.
    kwargs.update(resolution=672,positional_encoding_size=32)
    return RFDETRSegSmallConfig(**kwargs)
def compare_config(folder):
    p=read(folder/'training_config.json')
    b=read(REF/'training_config.json')
    changes={}
    for group in ['train_config','model_config','experiment']:
        assert set(b[group])==set(p[group])
        for k in p[group]:
            if b[group][k]!=p[group][k]:changes[group+'.'+k]=[b[group][k],p[group][k]]
    assert set(changes)=={'train_config.output_dir','model_config.resolution','experiment.name'},changes
    assert changes['model_config.resolution']==[384,672]
    return changes
class ShapeAudit(run.Audit):
    def __init__(self,out,initial):
        super().__init__(out,initial)
        self.ledger=[]
        self.train_seen=self.dev_seen=0
        self.ref=history(REF)
        self.last=0
    def on_train_start(self,trainer,pl_module):
        super().on_train_start(trainer,pl_module)
        assert self.initial==read(REF/'initial.json')['model_sha256'] and self.out==FIT
        cfg=compare_config(self.out)
        assert pl_module.model_config.resolution==672 and pl_module.model_config.positional_encoding_size==32
        net=pl_module.model
        pe=[(k,w) for k,w in net.named_parameters() if k.endswith('.position_embeddings') and w.ndim==3]
        assert len(pe)==1 and tuple(pe[0][1].shape[1:])==(1025,384)
        extra=dict(initial=self.initial,config_diff=cfg,pe_shape=list(pe[0][1].shape),pe_trainable=pe[0][1].requires_grad,
            trainable=sum(t.numel() for t in net.parameters() if t.requires_grad),params=sum(t.numel() for t in net.parameters()),
            pytorch=str(torch.__version__),precision=str(trainer.precision),protocol_sha=sha(REC/'protocol.json'))
        assert extra['params']==30685725 and not extra['pe_trainable']
        save(self.out/'config_audit.json',extra)
        print('Passed initialization:',extra,flush=True)
    def on_train_batch_start(self,trainer,pl_module,batch,batch_idx):
        assert tuple(batch[0].tensors.shape)==(2,3,672,672)
        self.train_seen+=2
    def on_validation_batch_start(self,trainer,pl_module,batch,batch_idx,dataloader_idx=0):
        if trainer.sanity_checking:return
        assert tuple(batch[0].tensors.shape)==(1,3,672,672)
        self.dev_seen+=1
    def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
        super().on_train_batch_end(trainer,pl_module,outputs,batch,batch_idx)
        if batch_idx in [0,9,49,99,199,299]:
            stats=dict(epoch=trainer.current_epoch+1,batch=batch_idx+1,step=trainer.global_step,shape=list(batch[0].tensors.shape),
              seconds=round(time.monotonic()-self.started,2),peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,1))
            save(self.out/'status.json',stats)
            if trainer.current_epoch==0:print('Live check',stats,flush=True)
    def on_validation_end(self,trainer,pl_module):
        super().on_validation_end(trainer,pl_module)
        if trainer.sanity_checking:return
        assert self.train_seen==600 and self.dev_seen==100
        self.train_seen=self.dev_seen=0
        epoch=trainer.current_epoch+1
        row=history(self.out)[-1]
        ref=self.ref[epoch-1]
        for field in ('epoch','step','images_seen','images_unique'):assert ref[field]==row[field]
        same=ref['order_sha256']==row['order_sha256']
        now=float(row['elapsed_s'])
        checkpoint=None
        if epoch in (14,20):
            fp=self.out/('epoch%02d.pt'%epoch)
            torch.save(pl_module.model.state_dict(),fp)
            checkpoint=sha(fp)
        self.ledger.append(dict(epoch=epoch,step=row['step'],train_size=672,train=600,valid_size=672,valid=100,
            same_image_order=same,step_seconds=(now-self.last)/150,extra_checkpoint=checkpoint,
            peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,1)))
        self.last=now
        save(self.out/'epoch_audit.json',self.ledger)
        print('Audited epoch',self.ledger[-1],flush=True)
def main():
    protocol=check()
    assert not FIT.exists(),'This runner will never overwrite an earlier run.'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert shutil.disk_usage(HERE).free>2_000_000_000
    argv=[str(Path(__file__)),FIT.name,'--mode','base','--batch','2','--lr','0.00001','--epochs','20','--seed','42']
    with patch.object(run,'RUNS',HERE),patch.object(run,'Audit',ShapeAudit),patch.object(models,'RFDETRSegSmallConfig',override_config),patch.object(sys,'argv',argv):
        run.main()
    stats=read(FIT/'run_summary.json')
    assert stats['completed'] and stats['steps']==3000 and stats['initial_model_sha256']==protocol['initial']
    assert len(read(FIT/'epoch_audit.json'))==20
    assert sha(FIT/'best.pt')==read(FIT/'best.json')['sha256']
    print('TRAINING COMPLETE',stats['seconds'],stats['peak_allocated_MiB'],flush=True)
if __name__=='__main__':main()
