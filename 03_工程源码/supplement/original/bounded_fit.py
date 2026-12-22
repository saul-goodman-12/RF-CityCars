"""Repeat the same locked fit while constraining the CUDA caching allocator.
No change to training, tensor values, postprocessing, callbacks' scoring or model selection.
"""
import time, datetime, faulthandler, json, sys, torch
from unittest.mock import patch
import train_input as original
from design import HERE, FIT, REC, read, save, sha, check
LIMIT=0.45
class ValidationLog(original.ShapeAudit):
    def note(self,trainer,stage,n):
        item=dict(epoch=trainer.current_epoch+1,step=trainer.global_step,kind=stage,batch=n,
                  elapsed_s=round(time.monotonic()-self.started,2),allocated_MiB=round(torch.cuda.memory_allocated()/2**20,2),
                  reserved_MiB=round(torch.cuda.memory_reserved()/2**20,2))
        with (self.out/'progress.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(item)+'\n')
        if stage in ['val_begin','val_end'] and trainer.current_epoch==0:print(item,flush=True)
        faulthandler.dump_traceback_later(155,repeat=False,file=sys.stderr)
    def on_train_start(self,trainer,pl_module):
        super().on_train_start(trainer,pl_module)
        self.note(trainer,'start',0)
    def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
        super().on_train_batch_end(trainer,pl_module,outputs,batch,batch_idx)
        if (batch_idx+1)%50==0:self.note(trainer,'train',batch_idx+1)
    def on_validation_epoch_start(self,trainer,pl_module):
        if not trainer.sanity_checking:
            torch.cuda.empty_cache()
            self.note(trainer,'val_begin',0)
    def on_validation_batch_start(self,trainer,pl_module,batch,batch_idx,dataloader_idx=0):
        super().on_validation_batch_start(trainer,pl_module,batch,batch_idx,dataloader_idx)
        if not trainer.sanity_checking and batch_idx<2:self.note(trainer,'val_input',batch_idx+1)
    def on_validation_batch_end(self,trainer,pl_module,outputs,batch,batch_idx,dataloader_idx=0):
        if not trainer.sanity_checking and (batch_idx<2 or (batch_idx+1)%10==0):
            self.note(trainer,'val',batch_idx+1)
    def on_validation_end(self,trainer,pl_module):
        super().on_validation_end(trainer,pl_module)
        if not trainer.sanity_checking:
            torch.cuda.empty_cache()
            self.note(trainer,'val_end',100)
def main():
    assert not FIT.exists()
    spec=check()
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(LIMIT,0)
    total=torch.cuda.get_device_properties(0).total_memory
    meta={'protocol':sha(REC/'protocol.json'),'wrapper':sha(HERE/'bounded_fit.py'),'runner':sha(HERE/'train_input.py'),
          'date':datetime.datetime.now().astimezone().isoformat(),'fraction':LIMIT,'limit_MiB':round(total*LIMIT/2**20,1),
          'adjustment':'Limit CUDA caching allocator, empty unused caches at validation boundaries, progress records and timeout stack diagnostics. All train and validation calculations, data, checkpoints, order checks and scoring retained.'}
    print('Memory control',meta,flush=True)
    save(REC/'allocator.json',meta)
    try:
        with patch.object(original,'ShapeAudit',ValidationLog):
            original.main()
    finally:faulthandler.cancel_dump_traceback_later()
if __name__=='__main__':main()
