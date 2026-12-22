"""Rebuild the offline mask previews and measurements from KITTI inference runs only."""
import numpy as np
from pycocotools import mask as mu
from pathlib import Path
import json,csv,base64,argparse
from PIL import Image
import sys

def spans(a):
    """Pack each horizontal span into a 32-bit unsigned int. 10 bits row, 11 left, 11 end."""
    assert a.shape[0]<1024 and a.shape[1]<2048
    y,x=np.where(np.diff(np.pad(a.astype(np.int8),((0,0),(1,1))),axis=1)!=0)
    assert np.all(y[::2]==y[1::2])
    b=(y[::2]<<22)+(x[::2]<<11)+x[1::2]
    return base64.b64encode(b.astype('<u4').tobytes()).decode('ascii')

def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def rows(f):
    with f.open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ['samples','runs','source','out']:ap.add_argument('--'+arg,type=Path,required=True)
    args=ap.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from make_matches import build,PLANS
    package={'configs':[],'images':{}}
    for r in rows(args.samples/'index.csv'):
        name=Path(r['filename']).stem
        gt=np.asarray(Image.open(args.samples/'labels'/r['filename']))
        cars=[spans(gt==v) for v in np.unique(gt) if 26000<=v<=26999]
        assert len(cars)==int(r['cars'])
        package['images'][name]=dict(w=gt.shape[1],h=gt.shape[0],gt=cars)
    for plan,settings in PLANS.items():
        run=args.runs/plan
        data=build(args.samples,run,args.source,settings)
        info=read(run/'run.json')
        for k in ['gpu','torch','precision','repeats','device']:
            assert info[k]==package.setdefault(k,info[k])
        pred=[read(path) for path in sorted(run.glob('*/predictions.json'))]
        times=rows(run/'timing.csv')
        for mode,table in data.items():
            obj=dict(key=plan+('_R'if mode=='refined'else''),name=f"{info['training_size']} / {info['inference_size']}"+(' + R' if mode=='refined' else ''),table=table,times={},masks={})
            for sample in pred:
                key=Path(sample['file']).stem
                obj['times'][key]=[float(r['ms']) for r in times if r['file']==sample['file'] and r['method']==mode]
                assert len(obj['times'][key])==info['repeats']
                obj['masks'][key]=[[i,p['score'],spans(mu.decode(p['segmentation']))] for i,p in enumerate(sample[mode]) if p['score']>=0.05]
            package['configs'].append(obj)
    args.out.write_text('/* KITTI Vision Benchmark Suite. Derived segmentation masks, CC BY-NC-SA 3.0. See samples/LICENSE.md */\nglobalThis.PANELS='+json.dumps(package,separators=(',',':'),allow_nan=False)+';\n',encoding='utf-8')
    print(args.out, args.out.stat().st_size)

if __name__=='__main__':main()
