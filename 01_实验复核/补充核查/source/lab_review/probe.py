"""Replay a no-car, ordinary, 32-crop and crowded image against RGB42 production code before full ablation."""
from ablate import verify,Source,OUT,CACHE,read,get,SEEDS,ALL,load_head,torch,cv2,low_photo,np,candidates,predictions,render,pack_mask,RUN,save
def probe():
    p=verify()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    refs={}
    for arm in ALL:
        label=arm+'42'
        folder=(RUN if arm in ['RGB','Shape'] else OUT/'fits')/label
        refs[label]=(arm,load_head(folder,torch.device('cuda'))[0])
    report=[]
    with Source() as src:
        for i in [4,116,146,94]:
            pic=src.image(p['files'][i])
            rec=get(CACHE/'base'/f'{i:03}.json.gz')
            base=rec['rows']['B384']
            regions=candidates(np.asarray(pic),base)
            answer=predictions(refs,regions,low_photo(pic))
            assert len(regions)==rec['counts']['RGB384']
            for name,(arm,_) in refs.items():
                after=list(base)
                for patch,delta in zip(regions,answer[name],strict=True):
                    seg,band=pack_mask(render(patch,delta,arm))
                    after[patch.index]=dict(base[patch.index],segmentation=seg,inner_strip=band)
                if name=='RGB42':assert rec['rows']['RGB384']==after
            report.append(dict(image=rec['iid'],selected=len(regions),all=len(base),all_equal=True))
    save(OUT/'pathway_probe.json',report)
    print(report)
if __name__=='__main__':probe()
