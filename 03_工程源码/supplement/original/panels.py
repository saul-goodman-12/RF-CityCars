"""Ground truth and audit for two fixed image panels. Inference never imports annotations."""
from design import HERE,REC,LOCAL,REF,BASE,OUT,CACHE,GT,IM,check,prior,read,save,table,sha,seq,csvread
from dataset import Source,get,put,truth
from citycars_lab.encoding import pack_mask
from citycars_refine.score import adjacency
from pycocotools import mask as mu
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np, zipfile
PANELS=('fresh','prior')
def images(panel):
    if panel=='fresh':return read(REC/'protocol.json')['new']['files']
    if panel=='prior':return read(OUT/'plan.json')['files']
    raise KeyError(panel)
def image_id(panel,slot):
    assert panel in PANELS and 0<=slot<240
    return (9001 if panel=='fresh' else 7001)+slot
def groups(ground):
    adj=adjacency(ground)
    return {'all':[item['image_id'] for item in adj],
            'adjacent':[item['image_id'] for item in adj if item['pairs']]}
def labels(panel):
    m=read(REC/'panels.json')[panel]
    fp=LOCAL/'gt_fresh.json.gz' if panel=='fresh' else CACHE/'label_3.json.gz'
    assert m['sha']==sha(fp)
    doc=get(fp)
    assert [r['file_name'] for r in doc['images']]==images(panel)
    assert [r['id'] for r in doc['images']]==m['groups']['all']
    return doc,m['groups']
def verify_independence(p):
    known=prior()
    cities={f.split('_')[0] for f in read(BASE/'data/citycars_main/manifest.json')['splits']['train']['files']}
    chosen=p['new']['files']
    with zipfile.ZipFile(IM) as z:
        source={Path(x.filename).name:(x.file_size,x.CRC) for x in z.infolist() if x.filename.endswith('_leftImg8bit.png')}
    assert len(chosen)==len(set(chosen))==len(set(map(seq,chosen)))==len({source[k] for k in chosen})==240
    out=dict(previous_files=len(known),files=len(chosen),same_name=len(set(chosen)&known),
        same_city_sequence=len(set(map(seq,chosen)) & set(map(seq,known))),
        same_crc_and_length=len({source[x] for x in known}&{source[x] for x in chosen}),
        in_train_cities=sum(f.split('_')[0] in cities for f in chosen))
    assert out['same_name']==out['same_city_sequence']==out['same_crc_and_length']==0
    assert p['new']['known_files']==out['previous_files']
    return out
def new_gt(files):
    doc=dict(images=[],annotations=[],categories=[dict(id=1,name='car')],info={})
    with Source(True) as source:
        for i,f in enumerate(files):
            ii=image_id('fresh',i)
            doc['images'].append(dict(id=ii,file_name=f,width=2048,height=1024))
            raw=source.image(f)
            ids=np.unique(raw[((raw>=26000)&(raw<27000))|(raw==26)])
            check_area=0
            for val in ids.tolist():
                m=raw==val
                mask,strip=pack_mask(m)
                area=int(mu.area(mask))
                assert np.array_equal(mu.decode(mask),m) and area==int(m.sum())
                check_area+=area
                doc['annotations'].append(dict(id=1+len(doc['annotations']),category_id=1,image_id=ii,
                    iscrowd=int(val==26),area=area,segmentation=mask,inner_strip=strip,bbox=mu.toBbox(mask).tolist()))
            assert check_area==int(np.count_nonzero((raw//1000==26)|(raw==26)))
    return doc
def inspect(doc,path,subsets):
    counts=Counter(a['image_id'] for a in doc['annotations'] if not a['iscrowd'])
    assert len(doc['images'])==len(subsets['all'])==240
    pixels=[a['area'] for a in doc['annotations'] if not a['iscrowd']]
    return dict(frames=240,empty_frames=240-len(counts),objects=sum(counts.values()),
        crowds=sum(a['iscrowd'] for a in doc['annotations']),
        adjacent_frames=len(subsets['adjacent']),adjacent_objects=sum(counts[i] for i in subsets['adjacent']),
        size_counts_disjoint=[sum(a<1024 for a in pixels),sum(1024<=a<9216 for a in pixels),sum(a>=9216 for a in pixels)],
        groups=subsets,sha=sha(path))
def main():
    cv2.setNumThreads(1)
    p=check()
    audit=verify_independence(p)
    new=new_gt(images('fresh'))
    path=LOCAL/'gt_fresh.json.gz'
    put(path,new)
    assert get(path)==new
    old,prior_groups=truth(3)
    assert groups(old)==prior_groups
    out=dict(fresh=inspect(new,path,groups(new)),prior=inspect(old,CACHE/'label_3.json.gz',prior_groups),
             overlap=audit,code=sha(Path(__file__)),plan=sha(REC/'protocol.json'))
    assert out['prior']['objects']==2265
    save(REC/'panels.json',out)
    table(REC/'panels.csv',[dict(panel=k,**{f:v for f,v in out[k].items() if f not in ('groups','sha')}) for k in PANELS])
    for k in PANELS:
        gt,split=labels(k)
        assert len(gt['images'])==len(split['all'])
        print(k,out[k]['objects'],out[k]['empty_frames'],out[k]['adjacent_frames'])
    print('Overlap',audit)
if __name__=='__main__':main()
