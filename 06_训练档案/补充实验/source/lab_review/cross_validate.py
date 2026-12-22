"""Independent seven-category pycocotools validation and archive-level split checks."""
from experiment import BASE,RUN,HERE,OUT,CACHE,IM,verify,read,save,seq,sha,table
from dataset import truth,get
from extra_plan import COCO
from pycocotools.coco import COCO as API
from pycocotools.cocoeval import COCOeval
from collections import Counter
from pathlib import Path
import zipfile,sys,numpy as np,copy,contextlib,io
def files():
    plan=verify()
    orig=read(BASE/'data/citycars_main/manifest.json')['splits']
    spl={key:d['files'] for key,d in orig.items()}
    p160=HERE.parent/'defense160/plan.json'
    if not p160.exists():p160=HERE/'plan160.json'
    assert sha(p160)==plan['previous_plan_sha']
    spl['previous300']=[im['file_name'] for im in read(RUN/'confirm/_annotations.coco.json')['images']]
    spl['previous160']=read(p160)['files']
    spl['new240']=plan['files']
    with zipfile.ZipFile(IM) as z:
        codes={Path(a.filename).name:(a.file_size,a.CRC) for a in z.infolist() if ('leftImg8bit/train/' in a.filename or 'leftImg8bit/val/' in a.filename) and a.filename.endswith('_leftImg8bit.png')}
    assert len(codes)==3475
    rows=[]
    for j,(key,names) in enumerate(spl.items()):
        assert len(names)==len(set(names)) and set(names)<=set(codes)
        for prev,old in list(spl.items())[:j]:
            records={seq(f) for f in old}
            oldcodes={codes[f] for f in old}
            cities={f.split('_')[0] for f in old}
            row=dict(current=key,previous=prev,images=len(names),same_filename=len(set(names)&set(old)),
                     same_archive_length_and_CRC=sum(codes[f] in oldcodes for f in names),
                     same_city_sequence=sum(seq(f) in records for f in names),same_city=sum(f.split('_')[0] in cities for f in names))
            rows.append(row)
            assert row['same_filename']==0 and row['same_archive_length_and_CRC']==0
            if key=='new240':assert row['same_city_sequence']==0
    assert len(set(map(seq,spl['new240'])))==240
    overlap={(r['current'],r['previous']):r['same_city_sequence'] for r in rows}
    assert overlap['previous300','test']==164 and overlap['valid','train']==34
    table(OUT/'file_audit.csv',rows)
    print([v for v in rows if v['current']=='new240'],flush=True)
def stock():
    docs={k:truth(k)[0] for k in COCO}
    gt=dict(info={},images=docs[1]['images'],annotations=[],categories=[dict(id=k,name=s) for k,s in COCO.items()])
    for k in COCO:
        for a in docs[k]['annotations']:
            gt['annotations'].append({**a,'category_id':k,'id':len(gt['annotations'])+1})
    pred={k:[] for k in ['A','Refined','CarOnly']}
    for i in range(240):
        base=get(CACHE/'multi'/f'{i:03d}.json.gz')
        guard=get(CACHE/'guard'/f'{i:03d}.json.gz')
        for k,nm in COCO.items():
            for arm in pred:
                selected=(guard['after'] if nm=='car' else base['A'][nm]) if arm=='CarOnly' else base[arm][nm]
                for a in selected:
                    pred[arm].append(dict(image_id=a['image_id'],category_id=k,score=a['score'],segmentation=a['segmentation']))
    rows=[]
    result=read(OUT/'car_guard.json')
    summary={row['name']:row for row in result['classes']}
    for arm,items in pred.items():
        with contextlib.redirect_stdout(io.StringIO()):
            api=API()
            api.dataset=copy.deepcopy(gt)
            api.createIndex()
            ev=COCOeval(api,api.loadRes(items),'segm')
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        values=[]
        for j,k in enumerate(ev.params.catIds):
            p=ev.eval['precision'][:,:,j,0,-1]
            val=float(p[p>=0].mean())*100
            known=summary[COCO[k]][{'A':'A','Refined':'all_classes','CarOnly':'only_car'}[arm]]
            assert abs(val-known)<1.e-8
            rows.append(dict(model=arm,cls=COCO[k],native_COCO_AP=val,by_class_AP=known,absolute_error=abs(val-known)))
            values.append(val)
        assert abs(100*ev.stats[0]-np.mean(values))<1.e-8
        print(arm,'all seven',np.mean(values),'n',len(items),flush=True)
    table(OUT/'official_api_replay.csv',rows)
if __name__=='__main__':
    files()
    stock()
