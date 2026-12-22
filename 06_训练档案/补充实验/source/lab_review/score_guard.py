"""Compute actual guarded car AP. Other labels are bit-identical and inherit the A result."""
from experiment import CACHE,OUT,read,table,sha,save
from dataset import get,truth
from evaluate import score,validated_rows,quick
from contrasts import single,resample_task
from extra_plan import COCO
import cv2
if __name__=='__main__':
    cv2.setNumThreads(1)
    base=read(OUT/'transfer.json')
    meta=read(OUT/'guard_meta.json')
    assert meta['totals']['noncar_changed']==0 and meta['all_labels_scores_boxes_equal']
    proof=validated_rows('guard')
    gt,groups=truth()
    preds=[]
    for i,im in enumerate(gt['images']):
        path=CACHE/'guard'/f'{i:03d}.json.gz'
        assert sha(path)==proof[i]['sha']
        item=get(path)
        assert item['f']==im['file_name']
        preds.extend(item['after'])
    base['car_Guard']=score('car_Guard',gt,preds,dict(all=groups['all']),multi=True)
    assert base['car_Guard']['box']==base['car_A']['box']
    for arm in ['car_A','car_Guard']:resample_task((arm,'mask'))
    comparison=single(base,'car_Guard','car_A','mask')
    rows=[]
    for nm in COCO.values():
        original=base[nm+'_A']['mask']['all']
        guarded=base['car_Guard']['mask']['all'] if nm=='car' else original
        original_mask=100*original['AP']
        guarded_mask=100*guarded['AP']
        rows.append(dict(name=nm,positives=original['positives'],A=original_mask,
                       all_classes=100*base[nm+'_Refined']['mask']['all']['AP'],only_car=guarded_mask,delta=guarded_mask-original_mask))
    table(OUT/'car_guard.csv',rows)
    save(OUT/'car_guard.json',dict(classes=rows,comparison=comparison,audit=meta))
    print('guard accuracy',comparison,flush=True)
