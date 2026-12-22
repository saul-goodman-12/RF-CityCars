"""Run the three configurations on the bundled KITTI subset. Never trains or reads Cityscapes."""
import argparse,sys,csv,hashlib,json,subprocess,tempfile,shutil,os
from pathlib import Path

def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def execute(lab,samples,output,device='cuda',repeats=5):
    with (samples/'index.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert len(rows)==12 and sorted(p.name for p in (samples/'images').glob('*.png'))==[r['filename'] for r in rows]
    for row in rows:
        for sub,key in [('images','image'),('labels','label'),('instance','instance')]:
            assert sha(samples/sub/row['filename'])==row[key+'_sha256']
    print('Verified paired KITTI images, instance maps and labels',len(rows),flush=True)
    output.mkdir(exist_ok=True,parents=True)
    for key,params in {'B384':['--model','384','--size','384','--head','RGB42'],
                       'T672':['--model','672','--size','672','--head','RGB42'],
                       'T864':['--model','672','--size','864','--baseline-only']}.items():
        dst=output/key
        if dst.exists():
            raise FileExistsError(dst)
        with tempfile.TemporaryDirectory(prefix='inference_',dir=output) as folder:
            subprocess.run([sys.executable,'-B','-I','-X','utf8',str(lab/'predict.py'),'--input',str(samples/'images'),'--device',device,'--repeat',str(repeats),'--output',folder,*params],check=True)
            timed,=list(Path(folder).iterdir())
            dst.mkdir()
            for src in sorted(timed.rglob('*')):
                if src.suffix in ('.csv','.json'):
                    f=dst/src.relative_to(timed)
                    f.parent.mkdir(exist_ok=True)
                    shutil.copyfile(src,f)
            assert len(list(dst.glob('*/predictions.json')))==len(rows)
            print('Saved raw measurements and predictions',key,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--samples',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cuda','cpu','auto'],default='auto')
    p.add_argument('--repeat',type=int,default=5)
    a=p.parse_args()
    execute(a.models.resolve(),a.samples.resolve(),a.output.resolve(),a.device,a.repeat)
