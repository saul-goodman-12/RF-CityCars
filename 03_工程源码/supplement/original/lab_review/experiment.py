"""Controlled coursework ablations. Read-only access to the upstream project."""
import os,sys,hashlib,json,csv,collections,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=Path(os.getenv('RFDETR_PROJECT',HERE.parents[2]))
ARCHIVE=Path(os.getenv('CITYSCAPES_ZIPS',BASE/'datasets'/'Cityscapes'))
RUN=BASE/'runs/citycars_1218'
OUT=HERE/'records'
CACHE=HERE/'local'
sys.path[:0]=[str(BASE),str(BASE/'src')]
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',NO_ALBUMENTATIONS_UPDATE='1')
SEEDS=[42,73,101]
TRIALS=['NoDetail','Binary','Direct','Photo','Low','Equal']
ALL=['RGB','Shape']+TRIALS
def inputs(raw,arm):
    from citycars_refine.head import inputs as original
    if arm not in ALL:raise ValueError(arm)
    x,b=original(raw,'shape' if arm=='Shape' else 'rgb')
    if arm in ('NoDetail','Direct','Photo'):x[:,3:6]=0.
    if arm=='Binary':
        x[:,7]=0.
        b=(raw[:,3]>127).float()*2-1
    if arm in ('Direct','Photo'):
        x[:,6 if arm=='Photo' else 7:]=0.
        b=b*0.
    return x,b
def render(p, output, arm):
    import numpy as np,cv2
    from citycars_refine.roi import paste
    if arm not in ALL or output.shape!=(128,128) or not np.isfinite(output).all(): raise ValueError(arm)
    if arm in ('Binary','Direct','Photo'):
        x,y,r,b=p.box
        out=p.mask.copy()
        z=cv2.resize(output.astype(np.float32),(r-x,b-y),interpolation=cv2.INTER_LINEAR)
        if arm=='Binary':z+=out[y:b,x:r].astype(np.float32)*2.-1.
        out[y:b,x:r]=z>0
        return out
    return paste(p,output)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    stage=p.with_suffix(p.suffix+'.part')
    stage.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str),'utf8')
    stage.replace(p)
def table(p,rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def seq(f):return f.rsplit('_',2)[0]
IM=ARCHIVE/'leftImg8bit_trainvaltest.zip'
GT=ARCHIVE/'gtFine_trainvaltest.zip'
def split():
    mf=sorted((BASE/'data').glob('citycars*/manifest.json'))
    old={f for p in mf for s in read(p)['splits'].values() for f in s['files']}
    old.update(x['file_name'] for x in read(RUN/'confirm/_annotations.coco.json')['images'])
    p160=HERE.parent/'defense160/plan.json'
    if not p160.exists():p160=HERE/'plan160.json'
    old.update(read(p160)['files'])
    used={seq(f) for f in old}
    with zipfile.ZipFile(IM) as fi,zipfile.ZipFile(GT) as fl:
        pool=[Path(f).name for f in fi.namelist() if 'leftImg8bit/train/' in f and f.endswith('_leftImg8bit.png')]
        anns={Path(f).name for f in fl.namelist() if 'gtFine/train/' in f and f.endswith('_gtFine_instanceIds.png')}
    assert len(set(pool))==len(pool)==2975
    unique={}
    for f in sorted(pool,key=lambda f:hashlib.sha256(('mechanism-v1/'+f).encode()).hexdigest()):
        if seq(f) not in used:unique.setdefault(seq(f),f)
    chosen=list(unique.values())[:240]
    assert len(chosen)==len(set(map(seq,chosen))-used)==240
    assert all(f.replace('_leftImg8bit.png','_gtFine_instanceIds.png') in anns for f in chosen)
    paths=[RUN.parent/'citycars_1217/B42/best.pt',RUN/'train_rois/meta.json',RUN/'dev_rois/meta.json']
    paths+=[RUN/f'{m}{s}/head.pt' for s in SEEDS for m in ['RGB','Shape']]
    paths+=[BASE/f'citycars_refine/{q}.py' for q in ['head','roi','train_head','patches','score','comparisons']]
    paths+=[BASE/'citycars_lab/metrics.py',BASE/'citycars_lab/encoding.py',BASE/'citycars_tools/fast.py']
    return dict(files=chosen,cities=dict(collections.Counter(f.split('_')[0] for f in chosen)),
        unselected_sequences=len(unique)-len(chosen),known_files=len(old),previous_plan_sha=sha(p160),
        selection='official train, remove city_sequence from earlier local manifests, confirm and defense160. Pick one per sequence in SHA256(mechanism-v1/+filename) order. Not unseen cities or an external dataset.',
        weights_and_code={str(p.relative_to(BASE)):sha(p) for p in paths+mf},
        seeds=SEEDS,arms=ALL,
        changes=dict(Low='Only replace native RGB with the actual normalized 384 input inverted to uint8 and resized to native size bilinearly; recompute detail.',
        NoDetail='Only zero the three RGB-minus-local-mean channels.',
        Binary='Replace both distance pathways with zero network channel and fixed +/-1 skip. Not a sweep of possible constants.',
        Equal='Only remove 3:1 pixel weighting of BCE. Keep Dice.',
        Direct='RGB and resized target mask, direct output. No colour differences, distance input or skip.',
        Photo='As Direct but also zero the mask. Region size and center still encode location.'),
        train='Same 3876+636 pair caches, initialization, order and flips as existing RGB of same seed. Same 24 epochs, batch 32, AdamW, earliest best development paired crop IoU. Same 228129 trainable parameters with unused channels zeroed. B42 always fixed.',
        primary='Difference of COCO-style mask AP RGB42 minus Low42 on the 240 car frames at 384. Paired image resampling, 1000 replicates, seed 1218. 73,101 are head-only replications. No tuning or selection on these frames.',
        secondary='B vs RGB, RGB vs Shape, NoDetail, Binary, Direct, Equal; Direct vs Photo. All-image mask AP and full boundary AP on adjacent images; compare fixed proposals. Report all signs, not corrected for multiple tests.',
        external_checks='Exploratory. Transfer original car RGB42 to A (COCO weights) at 384 for car, person incl rider, bike. Also compare B672 and RGB672. Other speed and practicality analyses exploratory. No claim of external dataset generalization.',
        precommit_files={name:sha(HERE/name) for name in ['experiment.py','fit.py','test_conditions.py']})
def verify():
    obj=read(OUT/'plan.json')
    assert sha(OUT/'plan.json')==(OUT/'plan.sha256').read_text('ascii').strip()
    assert all(sha(BASE/p)==key for p,key in obj['weights_and_code'].items())
    assert obj['arms']==ALL and obj['seeds']==SEEDS
    assert all(sha(HERE/p)==key for p,key in obj['precommit_files'].items())
    return obj
if __name__=='__main__':
    if (OUT/'plan.json').exists():print(verify()['cities'])
    else:
        obj=split()
        save(OUT/'plan.json',obj)
        (OUT/'plan.sha256').write_text(sha(OUT/'plan.json'),'ascii')
        print(obj['cities'],obj['known_files'],obj['unselected_sequences'],sha(OUT/'plan.json'))
