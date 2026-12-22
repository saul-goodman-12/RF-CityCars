# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Transfer only exact native RGB-head regions, leaving the frozen model and score rules intact."""
import cv2
import numpy as np
import torch

from citycars_refine.apply import corrections
from citycars_refine.head import Refinement
from citycars_refine.roi import SCORE, SIDE, Patch, _distance, paste, resized


def packed_boxes(masks: torch.Tensor) -> list[tuple[int, int, int, int]]:
    """Return cv2.boundingRect-compatible (x, y, w, h) rectangles for binary masks on the current device."""
    if masks.ndim != 3 or masks.dtype != torch.bool or not min(masks.shape[1:]):
        raise ValueError("Require [N,H,W] boolean masks")
    if not len(masks):
        return []
    _, height, width = masks.shape
    cols = masks.any(dim=1).byte()
    rows = masks.any(dim=2).byte()
    x = cols.argmax(dim=1)
    y = rows.argmax(dim=1)
    w = width - cols.flip((1,)).argmax(dim=1) - x
    h = height - rows.flip((1,)).argmax(dim=1) - y
    present = cols.bool().any(dim=1)
    result = torch.stack([x, y, w * present, h * present], dim=1)
    return [tuple(a) for a in result.tolist()]


def compact(raw: dict, rgb: np.ndarray) -> list[tuple[int, tuple[int, int, int, int], Patch]]:
    """Keep the exact area, 20% padding, clipped coordinates and crop order of the RGB arm."""
    h,w = rgb.shape[:2]
    scores, labels = raw["scores"], raw["labels"]
    if (rgb.shape != (h,w,3) or rgb.dtype != np.uint8 or raw["masks"].shape != (len(scores),1,h,w)
            or len(scores)!=len(labels) or raw["masks"].dtype != torch.bool):
        raise ValueError("Invalid RGB image, mask dtype or shape")
    indices = torch.where((labels==0) & (scores.float()>=SCORE))[0]
    if not len(indices):
        return []
    selected = raw["masks"].index_select(0,indices)[:,0]
    rects = packed_boxes(selected)
    windows, parts = [], []
    for row,(i,(x,y,dx,dy)) in enumerate(zip(indices.tolist(),rects)):
        if min(dx,dy)<3:
            continue
        padx, pady = max(7,round(dx*.2)), max(7,round(dy*.2))
        l,t,r,b = max(0,x-padx), max(0,y-pady), min(w,x+dx+padx), min(h,y+dy+pady)
        windows.append((i,(l,t,r,b)))
        parts.append(selected[row,t:b,l:r].reshape(-1))
    if not windows:
        return []
    buffer = torch.cat(parts).cpu().numpy().view(np.uint8)
    cursor, output = 0, []
    for i,(l,t,r,b) in windows:
        size = (r-l)*(b-t)
        cut = buffer[cursor:cursor+size].reshape(b-t,r-l)
        cursor += size
        if cv2.countNonZero(cut)<9:
            continue
        box = l,t,r,b
        own = cv2.resize(cut*255,(SIDE,SIDE),interpolation=cv2.INTER_LINEAR)
        x = np.dstack((resized(rgb,box),own,_distance(own),np.zeros_like(own)))
        output.append((i,box,Patch(i,(0,0,r-l,b-t),cut,x)))
    return output


@torch.inference_mode()
def adjust_rgb(raw: dict, rgb: np.ndarray, head: Refinement, mode: str) -> int:
    """Replace only the same RGB crops. No approximation, score change or output filtering."""
    if mode != "rgb":
        raise ValueError("RGB weights required. Use citycars_refine.native.adjust for shape or rival.")
    items = compact(raw,rgb)
    if not items:
        return 0
    patches = [p for _,_,p in items]
    output = corrections(head,mode,patches)
    if len(output)!=len(items):
        raise ValueError("Mismatched region count")
    merged = [paste(p,d).reshape(-1) for p,d in zip(patches,output)]
    dest = raw["masks"]
    data = torch.from_numpy(np.concatenate(merged).view(np.bool_)).to(dest.device)
    start = 0
    for i,(l,t,r,b),_ in items:
        n = (r-l)*(b-t)
        dest[i,0,t:b,l:r].copy_(data[start:start+n].reshape(b-t,r-l))
        start += n
    return len(items)
