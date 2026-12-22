"""Block evaluation of incomplete or misconfigured checkpoints."""
from design import REF,FIT,REC,OUT,BASE,RUN,HERE,read,sha,history,check,save,table
from pathlib import Path
from collections import Counter
import math
SIZES=(384,672,864)
SOURCES=('T384','T672','E14T672','E20T384','E20T672')
ORIGINAL={'T384_384':'B384','T384_672':'B672','T384_864':'B864','T384_672R':'RGB672'}
def mapping(key):
    if key in ('T384','T672'):return [key+'_'+str(i) for i in SIZES]+[key+'_672R']
    if key in SOURCES:return [key+'_672']
    raise KeyError(key)
KEYS=[label for k in SOURCES for label in mapping(k)]
def recipe():
    spec=check()
    a,b=[read(q/'training_config.json') for q in (REF,FIT)]
    diffs={sec+'.'+k:(a[sec][k],b[sec][k]) for sec in a for k in a[sec] if a[sec][k]!=b[sec][k]}
    assert all(set(a[k])==set(b[k]) for k in a)
    assert set(diffs)=={'model_config.resolution','experiment.name','train_config.output_dir'}
    assert diffs['model_config.resolution']==(384,672)
    assert read(FIT/'initial.json')==read(REF/'initial.json')
    assert read(FIT/'initial.json')['model_sha256']==spec['initial']
    c=read(FIT/'config_audit.json')
    assert c['initial']==spec['initial'] and c['protocol_sha']==sha(REC/'protocol.json')
    assert c['params']==30685725 and not c['pe_trainable']
    return diffs
def collect():
    fields=recipe()
    summaries=[read(q/'run_summary.json') for q in (REF,FIT)]
    ref,other=summaries
    assert all(other[k]==ref[k] for k in ('source_weights_sha256','data_sha256','annotations','torch','gpu','initial_model_sha256','mode'))
    for k in ('train','valid'):
        assert ref['annotations'][k]==sha(BASE/f'data/citycars_main/{k}/_annotations.coco.json')
    log=read(FIT/'epoch_audit.json')
    a,b=[history(q) for q in (REF,FIT)]
    assert len(log)==len(a)==len(b)==20
    lines=[]
    for i,(x,y,z) in enumerate(zip(a,b,log,strict=True),start=1):
        assert x['epoch']==y['epoch']==z['epoch']==i
        assert x['images_seen']==x['images_unique']==y['images_seen']==y['images_unique']==600
        assert x['step']==y['step']==z['step']==150*i
        assert z['train_size']==z['valid_size']==672 and z['train']==600 and z['valid']==100
        assert (x['order_sha256']==y['order_sha256'])==z['same_image_order']
        rec=dict(epoch=i,steps=i*150,identical_image_order=z['same_image_order'])
        for side,epoch in [('T384',x),('T672',y)]:
            rec[side+'_dev_mask']=epoch['val/segm_mAP_50_95']*100
            rec[side+'_dev_box']=epoch['val/mAP_50_95']*100
            rec[side+'_elapsed_s']=epoch['elapsed_s']
        lines.append(rec)
    assert all(t['completed'] and t['steps']==3000 for t in summaries)
    meta=[]
    for q,hist,summary in zip((REF,FIT),(a,b),summaries,strict=True):
        best=read(q/'best.json')
        bestrow=max(hist,key=lambda x:x['val/segm_mAP_50_95'])
        assert all(best[k]==v for k,v in bestrow.items()) and sha(q/'best.pt')==best['sha256']
        meta.append(dict(training_side=read(q/'training_config.json')['model_config']['resolution'],
           dev_mask_ap=100*summary['best_dev_mask_ap'],best_epoch=best['epoch'],steps=summary['steps'],seconds=summary['seconds'],
           allocated_MiB=summary['peak_allocated_MiB'],reserved_MiB=summary['peak_reserved_MiB'],sha256=best['sha256']))
    paths={'T384':REF/'best.pt','T672':FIT/'best.pt','E14T672':FIT/'epoch14.pt','E20T384':REF/'last.ckpt','E20T672':FIT/'epoch20.pt'}
    checks={k:sha(p) for k,p in paths.items()}
    assert checks['E14T672']==log[13]['extra_checkpoint'] and checks['E20T672']==log[19]['extra_checkpoint']
    assert checks['E20T384']==read(REC/'last_epoch_check.json')['ref_last']
    assert checks['T384']==read(OUT/'detector_meta.json')['weights']
    assert sha(RUN/'RGB42/head.pt')==read(OUT/'detector_meta.json')['head']
    table(REC/'curves.csv',lines)
    table(REC/'training.csv',meta)
    info=dict(protocol=sha(REC/'protocol.json'),versions=checks,curve=sha(REC/'curves.csv'),training=sha(REC/'training.csv'),
              identical_order_epochs=sum(t['same_image_order'] for t in log),hyperparameters_changed=fields,
              identical_init=ref['initial_model_sha256'],archives={'training':ref['annotations']['train'],'development':ref['annotations']['valid']})
    save(REC/'fit_comparison.json',info)
    return paths,info
def checkpoint(key,fp):
    import torch
    x=torch.load(fp,map_location='cpu',weights_only=True,mmap=True)
    if key=='E20T384':
        assert x['global_step']==3000 and x['epoch']==19 and all(k.startswith('model.') for k in x['state_dict'])
        x={k.removeprefix('model.'):v for k,v in x['state_dict'].items()}
    assert len(x)==401
    return x
if __name__=='__main__':print(collect()[1])
