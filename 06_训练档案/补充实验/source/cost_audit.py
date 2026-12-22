"""Read-only project check. Count registered parameters, selected crops and within-frame timing."""
import csv, json, os, hashlib, statistics as st
from pathlib import Path
from collections import defaultdict
import sys
root=Path(os.environ.get("RFDETR_PROJECT",r"./03_工程源码"))
sys.path[:0]=[str(root),str(root/'src')]
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',NO_ALBUMENTATIONS_UPDATE='1')
import numpy as np
import torch
from citycars_refine.plans import MAIN, RUN, OLD, read, sha, audit_run
from citycars_lab.run import config
from citycars_lab.models import make_module
from citycars_refine.train_head import load_head

def count(net):
    return sum(p.numel() for p in net.parameters())

def check():
    bdir=OLD/'B42' if (OLD/'B42').exists() else RUN/'B42'
    audit_run(bdir)
    b=make_module(config(MAIN,RUN,20,2,1e-5,42),init='legacy').model
    b.load_state_dict(torch.load(bdir/'best.pt',map_location='cpu',weights_only=True),strict=True)
    h,meta=load_head(RUN/'RGB42',torch.device('cpu'))
    assert meta['train']['weights_sha256']==sha(bdir/'best.pt')
    assert count(h)==meta['params']==228129
    print('base,head,total',count(b),count(h),count(b)+count(h),'increment%',100*count(h)/count(b))
    print('base model.parameters with requires_grad on loading',sum(t.numel() for t in b.parameters() if t.requires_grad))
    print('head FP32 parameter size in MiB',4*count(h)/2**20,'file bytes',(RUN/'RGB42/head.pt').stat().st_size)
    macs=[]
    def conv_cost(m,inputs,out):
        macs.append(out.numel()*(m.in_channels//m.groups)*m.kernel_size[0]*m.kernel_size[1])
    handles=[m.register_forward_hook(conv_cost) for m in h.modules() if isinstance(m,torch.nn.Conv2d)]
    with torch.inference_mode():
        h(torch.zeros((1,9,128,128)))
    for a in handles: a.remove()
    print('Conv2d MACs per crop only',sum(macs),'layers',len(macs))
    bench=RUN/'timing_compact'
    summary=read(bench/'result.json')
    assert sha(bench/'times.csv')==summary['times_sha256']
    assert read(RUN/'compact_check/proof.json')['exact_matches']
    rows=list(csv.DictReader((bench/'times.csv').open(encoding='utf-8-sig')))
    counts={}
    bypic=defaultdict(lambda:defaultdict(list))
    for r in rows:
        i=int(r['image_id']);key=r['name']
        if key!='B':
            assert counts.setdefault(i,int(r['refined']))==int(r['refined'])
        bypic[i][key].append(float(r['ms']))
    assert len(counts)==len(bypic)==50
    for method in summary['timings']:
        assert all(len(q[method])==3 for q in bypic.values())
        original=[float(r['ms']) for r in rows if r['name']==method]
        assert np.isclose(st.median(original),summary['timings'][method]['median_ms'])
        print(method,'p50, p95, mean',np.percentile(original,[50,95]),st.mean(original))
    print('crops in timed 50 total and average',sum(counts.values()),st.mean(counts.values()))
    print('head conv GMACs for average frame in timing',sum(macs)*st.mean(counts.values())/1e9)
    z=[]
    for i in sorted(bypic):
        t= bypic[i]
        baseline,ref,fast=[st.median(t[m]) for m in ('B','RGB_reference','RGB_compact')]
        z.append((i,counts[i],baseline,ref,fast,fast-baseline))
    for lo,hi in [(0,9),(10,19),(20,100),(0,100)]:
        t=np.array([v for v in z if lo<=v[1]<=hi])
        print('Crops per frame',lo,hi,'frames',len(t),'medians (K/B/standard/fast/paired delta)',np.median(t[:,1:],axis=0))
    results=read(RUN/'final/results.json')
    for typ in ('boundary_adjacent','mask_all'):
        for name in ('RGB42-B','RGB42-Shape42'):
            row=results['intervals'][typ][name]
            print(typ,name,np.array([row['estimate'],*row['interval']])*100)
    for lab in ('B','Shape42','RGB42','Shape73','RGB73','Shape101','RGB101'):
        m=results['models'][lab]
        print(lab,'mask and boundary AP',m['all']['mask']['AP']*100,m['adjacent']['boundary']['AP']*100)
    print('300 frames, selected regions',results['metadata']['RGB42']['refined'])
    print('audit OK')
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('w',newline='',encoding='utf-8-sig') as fp:
            writer=csv.writer(fp)
            writer.writerow(['开发图ID','细化候选数','基线中位数ms','常规细化中位数ms','快速细化中位数ms','快速相对基线多用ms'])
            writer.writerows(z)
if __name__=='__main__':check()
