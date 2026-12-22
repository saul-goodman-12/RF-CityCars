"""Label the second fixed-step contrast as supplementary; do not change protocol.json."""
from design import REC,REF,FIT,read,save,sha,check
def main():
    check()
    p=REC/'last_epoch_check.json'
    if p.exists():
        assert read(p)['ref_last']==sha(REF/'last.ckpt')
        return
    import torch
    d=torch.load(REF/'last.ckpt',map_location='meta',weights_only=True,mmap=True)
    assert d['global_step']==3000 and d['epoch']==19
    assert len(d['state_dict'])==401 and all(k.startswith('model.') for k in d['state_dict'])
    record=dict(description='Optional sensitivity after confirming that source last.ckpt can be read in weights_only mode. Compare epoch 20 vs epoch 20 on both panels at inference 672. Not the primary or a criterion for choosing a checkpoint.',
       ref_last=sha(REF/'last.ckpt'),layers=len(d['state_dict']),source=sha(REC/'protocol.json'),
       current_stage=read(FIT/'status.json'))
    save(p,record)
    print(record)
if __name__=='__main__':main()
