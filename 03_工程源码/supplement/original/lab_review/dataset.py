"""Decode only the fixed archived samples on demand. All data remain local."""
from experiment import IM,GT,CACHE,OUT,verify,read,sha,save,table
from extra_plan import SRC,COCO,confirm
import gzip,io,json,zipfile
from collections import Counter
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from pycocotools import mask as mu
from citycars_lab.encoding import pack_mask
from citycars_refine.score import adjacency

def put(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',filename='',compresslevel=2,mtime=0) as stream:
            stream.write(json.dumps(record,separators=(',',':'),allow_nan=False).encode('utf8'))
    tmp.replace(path)
def get(path):
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)
class Source:
    def __init__(self,gt=False):
        self.path=GT if gt else IM
        self.part='gtFine/train/' if gt else 'leftImg8bit/train/'
        self.ext='_gtFine_instanceIds.png' if gt else '_leftImg8bit.png'
    def __enter__(self):
        self.z=zipfile.ZipFile(self.path)
        self.keys={Path(k).name:k for k in self.z.namelist() if self.part in k and k.endswith(self.ext)}
        assert len(self.keys)==2975
        return self
    def __exit__(self,*args):self.z.close()
    def image(self,name):
        key=self.keys[name.replace('_leftImg8bit.png',self.ext)]
        with Image.open(io.BytesIO(self.z.read(key))) as im:
            assert im.size==(2048,1024)
            if self.path==GT:return np.asarray(im,dtype=np.int32)
            return im.convert('RGB')
def iid(i):return 7001+i
def build():
    cv2.setNumThreads(1)
    p=verify()
    confirm()
    docs={k:dict(images=[],annotations=[],categories=[dict(id=1,name=nm)],info={}) for k,nm in COCO.items()}
    totals={k:Counter() for k in COCO}
    with Source(True) as data:
        for i,f in enumerate(p['files']):
            im=dict(id=iid(i),file_name=f,width=2048,height=1024)
            idx=data.image(f)
            for doc in docs.values():doc['images'].append(im)
            for v in np.flatnonzero(np.bincount(idx.ravel())).tolist():
                cid=v if v<1000 else v//1000
                if cid not in SRC:continue
                k=SRC[cid]
                group=int(v<1000)
                m=idx==v
                r,b=pack_mask(m)
                assert np.array_equal(mu.decode(r),m) and mu.area(r)==m.sum()
                ann=docs[k]['annotations']
                ann.append(dict(id=len(ann)+1,category_id=1,image_id=iid(i),iscrowd=group,area=int(m.sum()),
                         segmentation=r,inner_strip=b,bbox=mu.toBbox(r).tolist()))
                totals[k]['crowd' if group else 'instances']+=1
            if (i+1)%60==0:print(i+1,flush=True)
    adj=adjacency(docs[3])
    rows=[]
    for k,doc in docs.items():
        path=CACHE/f'label_{k}.json.gz'
        put(path,doc)
        assert get(path)==doc
        rows.append(dict(cls=k,kind=COCO[k],positive_images=len({a['image_id'] for a in doc['annotations'] if not a['iscrowd']}),
                         instances=totals[k]['instances'],crowd=totals[k]['crowd'],sha=sha(path)))
    groups={'all':[r['image_id'] for r in adj],'adjacent':[r['image_id'] for r in adj if r['pairs']]}
    assert groups['all']==[iid(i) for i in range(240)]
    assert sum(r['cars'] for r in adj)==totals[3]['instances']
    rec=dict(plan=sha(OUT/'plan.json'),groups=groups,source=sha(Path(__file__)),classes=rows,
             pair_count=sum(len(r['pairs']) for r in adj),adjacent_cars=sum(r['cars'] for r in adj if r['pairs']),
             total=len(adj),adjacent=len(groups['adjacent']))
    save(OUT/'truth_audit.json',rec)
    table(OUT/'classes.csv',rows)
    print('Adjacency',rec['adjacent'],rec['adjacent_cars'],rec['pair_count'],totals,flush=True)
def truth(k=3):
    rec=read(OUT/'truth_audit.json')
    path=CACHE/f'label_{k}.json.gz'
    assert sha(OUT/'plan.json')==rec['plan']
    assert sha(path)==next(row['sha'] for row in rec['classes'] if row['cls']==k)
    doc=get(path)
    assert [im['file_name'] for im in doc['images']]==read(OUT/'plan.json')['files']
    return doc,rec['groups']
if __name__=='__main__':build()
