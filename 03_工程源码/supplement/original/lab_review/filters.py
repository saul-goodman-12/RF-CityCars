"""Grayscale guided filter baseline following He, Sun and Tang, ECCV 2010."""
import cv2,numpy as np
def guided(gray,p,r=8,eps=.01):
    if r<=0 or eps<=0 or gray.ndim!=2 or p.shape!=gray.shape:raise ValueError('invalid filter geometry')
    i=np.asarray(gray,dtype=np.float32)
    x=np.asarray(p,dtype=np.float32)
    def avg(a):
        return cv2.boxFilter(a,-1,(2*r+1,2*r+1),borderType=cv2.BORDER_REFLECT_101|cv2.BORDER_ISOLATED,normalize=True)
    mi,mx=avg(i),avg(x)
    var=np.maximum(avg(i*i)-mi*mi,0.)
    a=(avg(i*x)-mi*mx)/(var+eps)
    b=mx-a*mi
    return avg(a)*i+avg(b)

def image_filter(raw,rgb):
    import torch
    from citycars_tools.fast import compact
    # Retain identical candidate selection. This simple reference includes the common crop preparation.
    regions=compact(raw,rgb)
    if not regions:return 0
    parts=[]
    for _,(l,t,r,b),p in regions:
        gray=cv2.cvtColor(np.ascontiguousarray(rgb[t:b,l:r]),cv2.COLOR_RGB2GRAY).astype(np.float32)/255.
        parts.append((guided(gray,p.mask)>.5).reshape(-1))
    dest=raw['masks']
    contig=torch.from_numpy(np.concatenate(parts)).to(dest.device)
    j=0
    for index,(l,t,r,b),_ in regions:
        length=(b-t)*(r-l)
        dest[index,0,t:b,l:r].copy_(contig[j:j+length].reshape(b-t,r-l))
        j+=length
    return len(regions)
