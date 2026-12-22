"""Post-hoc 432 evaluation and uniform timing run. Complements three_class_check.py."""
from three_class_check import *

@torch.inference_mode()
def extra(original,dest):
    dest.mkdir(exist_ok=False,parents=True)
    context=json.loads((original/'setup.json').read_text(encoding='utf8'))
    assert context['source_sha']==sha(Path(__file__).with_name('three_class_check.py'))
    cv2.setNumThreads(1)
    pl.seed_everything(42,workers=True)
    folder,doc=dataset('valid')
    assert [r['id'] for r in doc['images']]==context['images']
    module,weights=load_arm('A',dest,{})
    module.eval().cuda()
    head,info=load_head(RUN/'RGB42',torch.device('cuda'))
    assert info['mode']=='rgb' and info['best_sha256']==context['head'] and weights==context['detector']
    assert sha(LABELS)==context['gt_archive']
    names=['COCO384','COCO432','COCO480','COCO384+RGB42']
    transforms={n:make_coco_transforms_square_div_64('val',n,scale_jitter=False) for n in (384,432,480)}
    def photo(rec):
        with Image.open(folder/rec['file_name']) as f:return f.convert('RGB')
    def run(name,im):
        n=384 if name==names[-1] else int(name[4:])
        torch.cuda.synchronize()
        t0=time.perf_counter()
        t=transforms[n](im,None)[0][None].to('cuda')
        assert tuple(t.shape)==(1,3,n,n)
        nt=NestedTensor(t,torch.zeros((1,n,n),dtype=torch.bool,device='cuda'))
        hw=torch.tensor([[im.height,im.width]],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw=module.model(nt)
            assert tuple(raw['pred_masks'].shape[-2:])==(n//4,n//4)
            out=module.postprocess(raw,hw)[0]
        count=0
        if name==names[-1]:
            a=out['labels']
            view=dict(out,labels=(~((a==1)|(a==2)|(a==3))).long())
            count=adjust_rgb(view,np.asarray(im),head,'rgb')
        torch.cuda.synchronize()
        return out,1000*(time.perf_counter()-t0),count
    warm=photo(doc['images'][90])
    for _ in range(3):
        for name in names:run(name,warm)
    print('Warmup done',flush=True)
    meta=dict(first_run=sha(original/'setup.json'),files=sha(Path(__file__)),methods=names,
              purpose='After observing 480 latency, evaluate 432 as the midpoint. All four timed together.',
              score='Only 432 newly scored, all other scores reused from original run.',
              timing='50 first frames, 4 passes, each method occupies each position once per frame, batch 1, decoded frame to native GPU masks')
    save(dest/'method.json',meta)
    times=[]
    for rep in range(4):
        for ix,rec in enumerate(doc['images'][:50]):
            im=photo(rec)
            j=(rep+ix)%4
            order=names[j:]+names[:j]
            if ix%2:order=order[::-1]
            for position,name in enumerate(order):
                output,ms,cnt=run(name,im)
                del output
                times.append(dict(rep=rep+1,image=rec['id'],method=name,position=position+1,ms=ms,refined=cnt))
        print('timing pass',rep+1,flush=True)
    table(dest/'latency.csv',times)
    summary=[]
    for m in names:
        t=[a['ms'] for a in times if a['method']==m]
        assert len(t)==200
        summary.append(dict(method=m,median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),
                            mean_ms=float(np.mean(t)),median_per_pass=[np.median(t[j:j+50]) for j in (0,50,100,150)]))
    save(dest/'latency.json',summary)
    print(summary,flush=True)
    gt,nt=truth(doc)
    records=[]
    for ix,rec in enumerate(doc['images']):
        out,_,_=run('COCO432',photo(rec))
        records.extend(predict_rows(out,rec['id']))
        del out
        if (ix+1)%25==0:print('scoring',ix+1,flush=True)
    mask=aps(gt,records,'segm')
    box=aps(gt,records,'bbox')
    with (original/'scores.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    for k,cat in NAMES.items():
        rows.append(dict(method='COCO432',category=cat,instances=nt[k],mask_AP=mask[k],box_AP=box[k],masks_changed=0))
        print(rows[-1],flush=True)
    for row in rows:
        result=next(t for t in summary if t['method']==row['method'])
        row.update(median_ms=result['median_ms'],p95_ms=result['p95_ms'])
    table(dest/'combined.csv',sorted(rows,key=lambda r:names.index(r['method'])))
    print('PASS',flush=True)
if __name__=='__main__':extra(Path(sys.argv[1]),Path(sys.argv[2]))
