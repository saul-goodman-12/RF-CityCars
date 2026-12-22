"""Additional frozen-weight tests. Local Cityscapes data stays inside its archives."""
import os,sys,json,hashlib,zipfile,io,csv,time,gzip,collections
from pathlib import Path
root=Path(os.getenv('RFDETR_PROJECT','./03_工程源码'))
archive=Path(os.getenv('CITYSCAPES_ZIPS','./datasets/Cityscapes'))
sys.path[:0]=[str(root),str(root/'src')]
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',NO_ALBUMENTATIONS_UPDATE='1')
run=root/'runs/citycars_1218'
images=archive/'leftImg8bit_trainvaltest.zip'
labels=archive/'gtFine_trainvaltest.zip'
arms=['B384','RGB384','Top3','B480','B672','RGB672']
size={a:(384 if a=='Top3' else int(a[-3:])) for a in arms}
def h(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
def tab(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]))
        c.writeheader()
        c.writerows(rows)
def seq(f):return f.rsplit('_',2)[0]
def plan(out):
    out.mkdir(parents=True,exist_ok=False)
    manifests=list(sorted((root/'data').glob('citycars*/manifest.json')))
    before={fn for p in manifests for v in read(p)['splits'].values() for fn in v['files']}
    before.update(x['file_name'] for x in read(run/'confirm/_annotations.coco.json')['images'])
    sequences={seq(f) for f in before}
    with zipfile.ZipFile(images) as fi,zipfile.ZipFile(labels) as fl:
        pot=[Path(f).name for f in fi.namelist() if 'leftImg8bit/train/' in f and f.endswith('_leftImg8bit.png')]
        ann={Path(f).name for f in fl.namelist() if 'gtFine/train/' in f and f.endswith('_gtFine_instanceIds.png')}
    assert len(set(pot))==len(pot)==2975
    choices=[f for f in pot if seq(f) not in sequences]
    sort=lambda f:hashlib.sha256(('defense-rf-v1/'+f).encode()).hexdigest()
    unique={}
    for f in sorted(choices,key=sort):
        unique.setdefault(seq(f),f)
    new=list(unique.values())[:160]
    assert all(f.replace('_leftImg8bit.png','_gtFine_instanceIds.png') in ann for f in new)
    assert len(new)==160==len({seq(f) for f in new}-sequences) and not before.intersection(new)
    paths=[root/'runs/citycars_1217/B42/best.pt',run/'RGB42/head.pt',root/'citycars_tools/fast.py',root/'citycars_refine/score.py',root/'citycars_lab/metrics.py']
    lock=dict(arms=arms,source=h(Path(__file__)),sha={str(p.relative_to(root)):h(p) for p in paths},
              split='Unused part of official train; exclude local train, dev, early test, confirm and smoke file prefixes city_sequence. No claim of city or domain independence.',
              all_train=len(pot),prior_known=len(before),eligible=len(choices),distinct_eligible=len(unique),
              prior_manifest={str(p.relative_to(root)):h(p) for p in manifests},selection='first unique-sequence frames ordered by SHA256(defense-rf-v1/ + filename)',
              files=new,city_count=dict(collections.Counter(f.split('_')[0] for f in new)),
              fixed='All methods use frozen B42. RGB arms use original frozen RGB42 with fast crop routine. Top3 takes at most three highest scoring car candidates BEFORE region size gates, stable order. No removal of detections.',
              outcomes='Primary replication RGB384-B384 adjacent-image boundary AP with mask AP guard. Other planned comparisons exploratory: Top3 and B480 against B384; B672 vs RGB384; RGB672 vs B672. Box AP, size AP, median, P95, paired image bootstrap 1000 seed 1218. All predictions kept.',
              timing='First 48 files x 6 passes, each method in each order position once per image. Warm up on existing dev. Batch 1, input decoded PIL to native masks on device, synchronized, includes CPU processing. No drawing, file reads or scoring timed. Shared model residency.')
    save(out/'plan.json',lock)
    print('Plan',h(out/'plan.json'),len(before),len(choices),len(new),lock['city_count'],flush=True)
def verify(out):
    p=read(out/'plan.json')
    assert all(h(root/path)==digest for path,digest in p['sha'].items())
    assert p['arms']==arms and p['source']==h(Path(__file__))
    return p
def infer(out):
    p=verify(out)
    import torch,numpy as np,cv2
    from PIL import Image
    from citycars_tools.speed import setup,adjust_rgb
    from citycars_lab.predict import serialize
    from citycars_refine.apply import fixed_detections
    from rfdetr.datasets.coco import make_coco_transforms_square_div_64
    cv2.setNumThreads(1)
    det,head,tag=setup()
    assert tag=='RGB42'
    trans={s:make_coco_transforms_square_div_64('val',s,scale_jitter=False) for s in set(size.values())}
    save(out/'runtime.json',dict(plan=h(out/'plan.json'),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
              py=sys.version,cv2=cv2.__version__,numpy=np.__version__,model=det.digest,head=h(run/'RGB42/head.pt')))
    def predict(pic,arm):
        det.transform=trans[size[arm]]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0=time.perf_counter()
        raw=det.raw(pic)
        count=0
        if arm.startswith('RGB'):
            count=adjust_rgb(raw,np.asarray(pic),head,'rgb')
        elif arm=='Top3':
            idx=torch.argsort(raw['scores'],descending=True,stable=True)
            ids=idx[raw['labels'][idx]==0][:3]
            gate=torch.ones_like(raw['labels'])
            gate[ids]=0
            count=adjust_rgb(dict(raw,labels=gate),np.asarray(pic),head,'rgb')
            assert count<=3
        torch.cuda.synchronize()
        return raw,dict(method=arm,ms=1000*(time.perf_counter()-t0),count=count,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    with torch.inference_mode(),zipfile.ZipFile(images) as z:
        files={Path(f).name:f for f in z.namelist() if 'leftImg8bit/train/' in f and f.endswith('leftImg8bit.png')}
        def get(f):
            with Image.open(io.BytesIO(z.read(files[f]))) as im:
                assert im.size==(2048,1024)
                return im.convert('RGB')
        warm=next((root/'data/citycars_main/valid').glob('*leftImg8bit.png'))
        with Image.open(warm) as im:pic=im.convert('RGB')
        for _ in range(2):
            for arm in arms:
                assert tuple(trans[size[arm]](pic,None)[0].shape)==(3,size[arm],size[arm])
                predict(pic,arm)
        print('Verified weights and input sizes',flush=True)
        cache=out/'local_predict'
        cache.mkdir(exist_ok=True)
        for i,f in enumerate(p['files']):
            dest=cache/f'{i:03}.json.gz'
            if dest.exists():continue
            pic=get(f)
            rows,counts={},{}
            for arm in arms:
                raw,meta=predict(pic,arm)
                counts[arm]=meta['count']
                rows[arm]=serialize(raw,5001+i,0,(1024,2048))
                del raw
            for a,b in [('B384','RGB384'),('B384','Top3'),('B672','RGB672')]:
                fixed_detections(rows[a],rows[b])
            assert counts['Top3']<=min(counts['RGB384'],3)
            changes=[j for j,(a,b) in enumerate(zip(rows['B384'],rows['Top3'])) if a['segmentation']!=b['segmentation']]
            top=sorted(range(len(rows['B384'])),key=lambda j:-rows['B384'][j]['score'])[:3]
            assert set(changes)<=set(top)
            with gzip.open(dest.with_suffix('.partial'),'wt',compresslevel=1,encoding='utf8') as stream:
                json.dump(dict(f=f,rows=rows,counts=counts),stream,separators=(',',':'))
            dest.with_suffix('.partial').replace(dest)
            if (i+1)%20==0:print('Masks verified',i+1,flush=True)
        print('Timing',flush=True)
        times=[]
        for rep in range(6):
            for i,f in enumerate(p['files'][:48]):
                pic=get(f)
                j=(i+rep)%6
                order=arms[j:]+arms[:j]
                if i%2:order=order[::-1]
                for rank,arm in enumerate(order):
                    raw,row=predict(pic,arm)
                    del raw
                    times.append(dict(pass_id=rep+1,image_id=5001+i,position=rank+1,**row))
            print('Timing pass',rep+1,flush=True)
        tab(out/'timing.csv',times)
        print('INFERENCE PASS',len(times),flush=True)
if __name__=='__main__':
    cmd,folder=sys.argv[1:3]
    {'plan':plan,'infer':infer}[cmd](Path(folder))
