"""Serialize native RF-DETR masks for COCO evaluation without lossy resizing."""
from math import hypot

import cv2
import numpy as np
from pycocotools import mask as mu


def _compressed(rle: dict) -> dict:
    """Make pycocotools' byte string JSON compatible."""
    return {"size": list(rle["size"]), "counts": rle["counts"].decode("ascii")}


def _native_rle(crop: np.ndarray, x: int, y: int, height: int, width: int) -> dict:
    """Lift transitions in a tight crop back to indices in the full Fortran layout.

    A column touching both ends can continue into the next column without a
    transition. Use the reference encoder in that special case.
    """
    h,w = crop.shape
    full_size = height*width
    if h == height or crop.size > full_size//3:
        full = np.zeros((height,width),dtype=np.uint8,order="F")
        full[y:y+h,x:x+w] = crop
        return _compressed(mu.encode(full))
    if not h or not w:
        runs = [full_size]
    else:
        cols = np.zeros((w,h+2),np.uint8)
        cols[:,1:-1] = crop.T
        i,j = np.nonzero(cols[:,1:] != cols[:,:-1])
        edges = (i+x)*height+(j+y)
        # A last 1 at the bottom-right pixel needs no trailing zero run.
        if len(edges) and edges[-1]==full_size:
            edges = edges[:-1]
        runs = np.diff(np.r_[0,edges,full_size]).tolist()
    return _compressed(mu.frPyObjects({"size":[height,width],"counts":runs},height,width))


def pack_mask(mask: np.ndarray) -> tuple[dict,dict]:
    """Encode a binary mask and its inner strip using the full-image width rule."""
    if mask.ndim != 2 or mask.dtype not in (np.uint8, np.bool_) or not mask.size:
        raise ValueError("Expected nonempty uint8 or bool 2D mask")
    a = np.ascontiguousarray(mask).view(np.uint8)
    if a.max()>1:
        raise ValueError("Expected binary masks")
    height,width = a.shape
    x,y,w,h = cv2.boundingRect(a)
    crop = a[y:y+h,x:x+w]
    full = _native_rle(crop,x,y,height,width)
    steps = max(1,round(hypot(height,width)*.005))
    if min(h,w) <= 2*steps:
        return full, full
    inner = cv2.erode(crop, np.ones((3,3),dtype=np.uint8), iterations=steps,
                      borderType=cv2.BORDER_CONSTANT | cv2.BORDER_ISOLATED, borderValue=0)
    return full,_native_rle(crop-inner,x,y,height,width)


def pack_image(image_id: int, car_label: int, labels: np.ndarray, scores: np.ndarray,
               xyxy: np.ndarray, masks: np.ndarray) -> list[dict]:
    """Keep car candidates at any score, including empty predicted masks."""
    n = len(labels)
    if (labels.shape != (n,) or scores.shape != (n,) or xyxy.shape != (n,4)
            or masks.ndim!=3 or masks.shape[0]!=n or not np.isfinite(scores).all()
            or not np.isfinite(xyxy).all() or (scores<0).any() or (scores>1).any()):
        raise ValueError("Invalid detections")
    rows = []
    for index in np.flatnonzero(labels==car_label):
        x,y,x2,y2 = map(float,xyxy[index])
        if x2<x or y2<y:
            raise ValueError("Inverted xyxy box")
        full,strip = pack_mask(masks[index])
        rows.append({"image_id":int(image_id),"category_id":1,"score":float(scores[index]),
                     "bbox":[x,y,x2-x,y2-y], "segmentation":full, "inner_strip":strip})
    return rows

