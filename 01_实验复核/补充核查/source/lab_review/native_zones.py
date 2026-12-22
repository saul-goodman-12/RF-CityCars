"""Native-resolution sensitivity of the within-car contrast and diagnostic of overlapping ownership."""
from locality import original,fresh,resample
from pixels import match
from experiment import HERE,OUT,RUN,table,save,sha
from citycars_lab.subsets import decode
from citycars_lab.geometry import disk
import cv2,numpy as np,sys
from collections import defaultdict
from pathlib import Path
def zone(mask,r):
    padded=np.pad(mask,1)
    dist=lambda v:cv2.distanceTransform(v,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    outer=dist(1-padded)
    edge=(outer<=r)&(dist(padded)<=r)
    return edge,outer<=2*r

def main(which):
    cv2.setNumThreads(1)
    r=8
    items=defaultdict(list)
    sectors=[]
    pairs=[]
    frame_ids=[]
    link_count=0
    for doc,iid,records in (original() if which=='old300' else fresh()):
        if not frame_ids:
            for a in doc['annotations']:
                if not a['iscrowd']:items[a['image_id']].append(a)
        frame_ids.append(iid)
        gt=items[iid]
        idx=match(gt,records['B'])
        local=[]
        for i,obj in enumerate(gt):
            a=decode(obj)
            x,y,w,h=cv2.boundingRect(a)
            left,top,rt,bt=max(0,x-2*r),max(0,y-2*r),min(a.shape[1],x+w+2*r),min(a.shape[0],y+h+2*r)
            z=np.s_[top:bt,left:rt]
            m=np.ascontiguousarray(a[z])
            edge,cover=zone(m,r)
            pred={k:decode(records[k][idx[i]])[z].copy().astype(bool) for k in ['B','RGB42']} if i in idx else {}
            local.append(dict(rect=(left,top,rt,bt),band=edge,cover=cover,near=np.zeros_like(edge),target=m.astype(bool),pred=pred))
        for i,a in enumerate(local):
            for j in range(i+1,len(local)):
                b=local[j]
                x0,y0,x1,y1=a['rect']
                u0,v0,u1,v1=b['rect']
                l,t,h,w=max(x0,u0),max(y0,v0),min(y1,v1),min(x1,u1)
                if h<=t or w<=l:continue
                s=np.s_[t-y0:h-y0,l-x0:w-x0]
                q=np.s_[t-v0:h-v0,l-u0:w-u0]
                ea=a['band'][s]&b['cover'][q]
                if not ea.any():continue
                eb=b['band'][q]&a['cover'][s]
                if not eb.any():continue
                a['near'][s]|=ea
                b['near'][q]|=eb
                link_count+=1
                if i not in idx or j not in idx:continue
                common=ea|eb
                ta=a['target'][s][common]
                tb=b['target'][q][common]
                assert not (ta&tb).any()
                row=dict(image=iid,id1=gt[i]['id'],id2=gt[j]['id'],pixels=len(ta))
                for name in ('B','RGB42'):
                    pa=a['pred'][name][s][common]
                    pb=b['pred'][name][q][common]
                    wrong=(ta!=pa).astype(np.float32)+(tb!=pb)
                    total=2*len(pa)
                    row[name]=float(wrong.sum()/total)
                    row[name+'_double']=float(wrong[pa&pb].sum()/total)
                    row[name+'_neither']=float(wrong[~pa&~pb].sum()/total)
                    row[name+'_one']=float(wrong[pa!=pb].sum()/total)
                    assert abs(row[name]-sum(row[name+'_'+k] for k in ('double','neither','one')))<1.e-6
                row['gain']=row['B']-row['RGB42']
                pairs.append(row)
        for i,a in enumerate(local):
            if i not in idx:continue
            near=a['near']
            other=a['band']&~near
            if not near.any() or not other.any():continue
            rec=dict(image=iid,ann=gt[i]['id'],nnear=int(near.sum()),nother=int(other.sum()))
            for key in ['B','RGB42']:
                err=a['target']!=a['pred'][key]
                rec[key+'_near']=float(err[near].mean())
                rec[key+'_other']=float(err[other].mean())
            rec['near_gain']=rec['B_near']-rec['RGB42_near']
            rec['other_gain']=rec['B_other']-rec['RGB42_other']
            rec['excess']=rec['near_gain']-rec['other_gain']
            sectors.append(rec)
        if len(frame_ids)%75==0:print(len(frame_ids),len(sectors),len(pairs),flush=True)
    assert len(set(frame_ids))==len(frame_ids)==(300 if which=='old300' else 240)
    table(OUT/f'sectors_native_{which}.csv',sectors)
    table(OUT/f'pairs_native_{which}.csv',pairs)
    sr=resample(sectors,frame_ids,list(sectors[0])[4:])
    pr=resample(pairs,frame_ids,list(pairs[0])[4:])
    save(OUT/f'native_{which}.json',dict(within_car=sr,pair=pr,total_pairs=link_count,frames=len(frame_ids),
        script=sha(Path(__file__)),scope='Original resolution 2048x1024, circular radius 8 border and 16 proximity. Alternative definition, not identical pair set. Positive gain = B minus refined. double/neither/one partition error among two mask labels by number of predictions claiming each pixel, in percentage points.'))
    print('mean',sr['mean_pct'],sr['intervals']['excess'],flush=True)
    print('pair',pr['n'],link_count,pr['mean_pct'],flush=True)
if __name__=='__main__':
    assert sys.argv[1] in ['old300','new240']
    main(sys.argv[1])
