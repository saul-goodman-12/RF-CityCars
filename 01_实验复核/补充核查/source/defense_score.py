"""Score only after inference and timing. All groups, including zero-car frames, kept."""
from defense_run import *
import numpy as np
from PIL import Image
import cv2
from pycocotools import mask as mu
from citycars_refine.score import prepare,adjacency,evaluate_predictions,write_scores,paired_ap
from citycars_refine.apply import fixed_detections
from citycars_lab.encoding import pack_mask

def assess(out):
    cv2.setNumThreads(1)
    p=verify(out)
    assert h(out/'plan.json')==read(out/'runtime.json')['plan']
    with (out/'timing.csv').open(encoding='utf-8-sig') as f:times=list(csv.DictReader(f))
    assert len(times)==48*6*6
    table=[]
    for arm in arms:
        ms=[float(x['ms']) for x in times if x['method']==arm]
        peaks=[float(x['peak_MiB']) for x in times if x['method']==arm]
        assert len(ms)==288
        table.append(dict(arm=arm,median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),max_allocated_MiB=max(peaks),
                          medians_by_round=[float(np.median(ms[i:i+48])) for i in range(0,288,48)]))
    doc=dict(images=[],categories=[dict(id=1,name='car')],annotations=[])
    allpred={a:[] for a in arms}
    counts={a:[] for a in arms}
    proof=[]
    with zipfile.ZipFile(labels) as z:
        labels_by_name={Path(k).name:k for k in z.namelist() if 'gtFine/train/' in k and k.endswith('_gtFine_instanceIds.png')}
        for i,f in enumerate(p['files']):
            final=out/'local_predict'/f'{i:03}.json.gz'
            with gzip.open(final,'rt',encoding='utf8') as fp:raw=json.load(fp)
            assert raw['f']==f
            iid=i+5001
            proof.append(dict(id=iid,filename=f,sha_prediction=h(final),**raw['counts']))
            for arm in arms:
                assert all(r['image_id']==iid for r in raw['rows'][arm])
                allpred[arm].extend(raw['rows'][arm])
                counts[arm].append(raw['counts'][arm])
                if i<48:
                    matching=[r for r in times if r['method']==arm and int(r['image_id'])==iid]
                    assert sorted(int(r['position']) for r in matching)==[1,2,3,4,5,6]
                    assert all(int(r['count'])==raw['counts'][arm] for r in matching)
            doc['images'].append(dict(id=iid,width=2048,height=1024,file_name=f))
            name=f.replace('_leftImg8bit.png','_gtFine_instanceIds.png')
            with Image.open(io.BytesIO(z.read(labels_by_name[name]))) as im:idx=np.asarray(im,dtype=np.int32)
            assert idx.shape==(1024,2048)
            for v in np.flatnonzero(np.bincount(idx.ravel())):
                if v!=26 and not 26000<=v<27000:continue
                m=idx==v
                seg,strip=pack_mask(m)
                assert int(m.sum())==mu.area(seg) and np.array_equal(m,mu.decode(seg))
                doc['annotations'].append(dict(id=len(doc['annotations'])+1,image_id=iid,
                    iscrowd=int(v==26),area=int(m.sum()),category_id=1,bbox=mu.toBbox(seg).tolist(),segmentation=seg,inner_strip=strip))
    for a,b in [('B384','RGB384'),('B384','Top3'),('B672','RGB672')]:fixed_detections(allpred[a],allpred[b])
    tab(out/'predictions_audit.csv',proof)
    adj=adjacency(doc)
    groups={'all':[a['image_id'] for a in adj],'adjacent':[a['image_id'] for a in adj if a['pairs']]}
    assert len(groups['all'])==160
    summary=dict(plan=h(out/'plan.json'),score_source=h(Path(__file__)),n=len(adj),adjacent=len(groups['adjacent']),
            total_cars=sum(i['cars'] for i in adj),n_pairs=sum(len(i['pairs']) for i in adj),empty=sum(i['cars']==0 for i in adj),
            crowd=sum(i['iscrowd'] for i in doc['annotations']),counts={a:sum(v) for a,v in counts.items()})
    print(summary,flush=True)
    blocks={'mask':{},'boundary':{}}
    metrics={}
    for t in table:
        a=t['arm']
        stats,raw=evaluate_predictions(doc,allpred[a],groups)
        metrics[a]=stats
        for kind in blocks:blocks[kind][a]=raw[kind]
        t.update(mask=100*stats['all']['mask']['AP'],boundary=100*stats['adjacent']['boundary']['AP'],box=100*stats['all']['box']['AP'],
                 **{s:100*stats['sizes'][s] for s in ['small','medium','large']},refined=sum(counts[a]))
        print(a,*(round(t[k],3) for k in ['mask','boundary','box','median_ms','p95_ms']),flush=True)
    for a,b in [('B384','RGB384'),('B384','Top3'),('B672','RGB672')]:
        assert metrics[a]['all']['box']==metrics[b]['all']['box']
    summary.update(table=table)
    tab(out/'summary.csv',[{k:v for k,v in x.items() if k!='medians_by_round'} for x in table])
    save(out/'summary.json',summary)
    save(out/'metrics.json',metrics)
    if not (out/'all_AP.csv').exists():write_scores(out/'all_AP.csv',metrics)
    interval={}
    for kind,scope in [('mask','all'),('boundary','adjacent')]:
        sims=paired_ap(blocks[kind],groups[scope],1000)
        for label,c in sims.items():
            a,b=label.split('-')
            assert abs((metrics[a][scope][kind]['AP']-metrics[b][scope][kind]['AP'])-c['estimate'])<1e-9
        interval[kind]=sims
        print('1000 paired draws',kind,sims['RGB384-B384'],flush=True)
        save(out/'intervals.json',interval)
    print('SCORE PASS',flush=True)
if __name__=='__main__':assess(Path(sys.argv[1]))
