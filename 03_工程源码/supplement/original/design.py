"""Immutable inputs, train-size intervention and holdout plan. Run before fitting."""
from pathlib import Path
import sys, os, json, csv, hashlib, zipfile
from collections import Counter
HERE=Path(__file__).resolve().parent
LAB=HERE.parent/'lab_review'
if not LAB.exists():LAB=HERE/'lab_review'
sys.path.insert(0,str(LAB))
from experiment import RUN,BASE,ARCHIVE,OUT,CACHE,GT,IM,seq,save,read,sha,table
REF=RUN.parent/'citycars_1217'/'B42'
FIT=HERE/'fit672'
REC=HERE/'records'
LOCAL=HERE/'local'
for p in (REC,LOCAL):p.mkdir(exist_ok=True)
def csvread(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def history(p):
    return [json.loads(x) for x in (p/'history.jsonl').read_text(encoding='utf-8').splitlines()]
def prior():
    manifests=sorted((BASE/'data').glob('citycars*/manifest.json'))
    files={f for m in manifests for group in read(m)['splits'].values() for f in group['files']}
    files.update(x['file_name'] for x in read(RUN/'confirm/_annotations.coco.json')['images'])
    older=HERE.parent/'defense160/plan.json'
    if not older.exists():older=HERE/'plan160.json'
    files.update(read(older)['files'])
    files.update(read(OUT/'plan.json')['files'])
    return files
def fresh():
    known=prior()
    used=set(map(seq,known))
    with zipfile.ZipFile(IM) as images,zipfile.ZipFile(GT) as labels:
        pool={Path(x.filename).name:x for x in images.infolist() if 'leftImg8bit/train/' in x.filename and x.filename.endswith('_leftImg8bit.png')}
        old={(x.file_size,x.CRC) for x in images.infolist() if Path(x.filename).name in known}
        anno={Path(z).name for z in labels.namelist() if 'gtFine/train/' in z and z.endswith('_gtFine_instanceIds.png')}
    assert len(pool)==2975
    eligible={}
    for name in sorted(pool,key=lambda f:hashlib.sha256(('rf-trainsize-confirm-v1/'+f).encode()).digest()):
        z=pool[name]
        if seq(name) in used or (z.file_size,z.CRC) in old:continue
        eligible.setdefault(seq(name),name)
    chosen=list(eligible.values())[:240]
    assert len(set(map(seq,chosen))-used)==len(chosen)==240
    assert all(n.replace('_leftImg8bit.png','_gtFine_instanceIds.png') in anno for n in chosen)
    return dict(files=chosen,known_files=len(known),cities=dict(Counter(f.split('_')[0] for f in chosen)),
                remaining=len(eligible)-240,algorithm='Official training split. Exclude city_sequence, names and same file length + CRC from all earlier experiment manifests, confirm, 160 and 240 panels. Sort by SHA256(rf-trainsize-confirm-v1/+filename). First 240 unique city_sequence. Same dataset, not external data.')
def create():
    summary=read(REF/'run_summary.json')
    assert summary['completed'] and summary['steps']==3000
    assert read(REF/'best.json')['epoch']==14 and sha(REF/'best.pt')==read(REF/'best.json')['sha256']
    assert read(REF/'training_config.json')['model_config']['resolution']==384
    code=['models.py','run.py','trace.py']
    for f in code:assert sha(BASE/'citycars_lab'/f)==sha(REF/'scripts'/f)
    sources=[BASE/'citycars_lab'/f for f in code]+[BASE/'src/rfdetr'/f for f in ['config.py','datasets/coco.py','training/module_data.py','training/module_model.py','models/backbone/dinov2_with_windowed_attn.py']]
    sources+=[REF/f for f in ['run_summary.json','best.json','history.jsonl','best.pt','training_config.json','initial.json']]
    sources+=[RUN/'RGB42/head.pt',BASE/'weights/rf-detr-seg-small.pt',BASE/'data/citycars_main/manifest.json']
    output=dict(phase='Local advance specification, not an external registration',seed=42,training_input=672,epochs=20,batch=2,accum=2,
        recipe='Same pretraining, same car class row initialization, 32x32 learned PE (frozen encoder), full-sample resolution 672 using runtime interpolation, same training and development datasets, same optimizer, batch and number of steps as B42. No multiscale training or scale jitter. Check actual tensor shapes and order hashes each epoch. No fine-tuning from B42.',
        selection='Compare best checkpoints selected by highest development mask AP at the training size, earliest tie. Also compare both at fixed epoch 14, chosen before the new run to match the historical B42 best epoch.',
        primary='New 240 distinct sequence sample below. Difference in all-image car mask AP points at 672 inference, train672 best minus train384 best. Identical postprocessing. Image-paired nonparametric bootstrap 1000 draws seed 1218, percentile interval. One fit per training size. Report either sign. Do not tune on this sample.',
        secondary='Report both training sizes at 384, 672 and 864 inference on new sample, plus the original 240 for comparison. Also test the frozen previous RGB42 head at 672 on both bases, clearly labelled transfer, without retraining the head. Own-size selection vs the fixed epoch 14 diagnostic. All auxiliary analyses exploratory. Equal steps, not equal compute. No training at 864.',
        new=fresh(),previous_sha=sha(OUT/'plan.json'),initial=summary['initial_model_sha256'],source={p.relative_to(BASE).as_posix():sha(p) for p in sources},scripts={a:sha(HERE/a) for a in ['design.py','train_input.py']})
    save(REC/'protocol.json',output)
    (REC/'protocol.sha256').write_text(sha(REC/'protocol.json'),'ascii')
def check():
    assert sha(REC/'protocol.json')==(REC/'protocol.sha256').read_text('ascii').strip()
    d=read(REC/'protocol.json')
    assert sha(OUT/'plan.json')==d['previous_sha']
    assert all(sha(BASE/k)==v for k,v in d['source'].items())
    assert all(sha(HERE/k)==v for k,v in d['scripts'].items())
    return d
if __name__=='__main__':
    if not (REC/'protocol.json').exists():create()
    p=check()
    print('Protocol saved',p['new']['cities'],p['new']['remaining'],sha(REC/'protocol.json'))
