# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Exact features from native dense masks for image-by-image inference without RLE encoding."""
import cv2
import numpy as np
import torch

from .apply import corrections
from .head import Refinement
from .roi import DUPLICATE, SCORE, SIDE, Patch, _distance, paste, resized


def native_patches(image: np.ndarray, masks: np.ndarray, scores: np.ndarray,
                   use_neighbors: bool = True) -> list[Patch]:
    """Equivalent to the cached path on dense outputs. No annotation or box target is used."""
    if masks.shape != (len(scores), *image.shape[:2]) or masks.dtype != np.uint8:
        raise ValueError("Expected native binary uint8 masks and one confidence per mask")
    height, width = image.shape[:2]
    active = {}
    for i, (mask, score) in enumerate(zip(masks, scores)):
        if float(score) < SCORE:
            continue
        x, y, w, h = cv2.boundingRect(mask)
        if min(w, h) >= 3:
            area = cv2.countNonZero(mask[y:y+h, x:x+w])
            if area >= 9:
                active[i] = (x, y, x+w, y+h, area)
    result = []
    for i, (left, top, right, bottom, area) in active.items():
        dx = max(7, round((right-left)*.20))
        dy = max(7, round((bottom-top)*.20))
        box = max(0, left-dx), max(0, top-dy), min(width, right+dx), min(height, bottom+dy)
        x, y, r, b = box
        neighbor = np.zeros((b-y, r-x), np.uint8)
        if use_neighbors:
            for j, (xj, yj, rj, bj, other_area) in active.items():
                if i == j or xj >= r or yj >= b or rj <= x or bj <= y:
                    continue
                c0, c1 = max(left, xj), min(right, rj)
                t0, t1 = max(top, yj), min(bottom, bj)
                if c0 < c1 and t0 < t1:
                    inter = cv2.countNonZero(masks[i, t0:t1, c0:c1] & masks[j, t0:t1, c0:c1])
                    if inter / (area + other_area - inter) >= DUPLICATE:
                        continue
                strength = np.uint8(round(255 * float(scores[j])))
                np.maximum(neighbor, strength*masks[j, y:b, x:r], out=neighbor)
        own = cv2.resize(masks[i, y:b, x:r]*255, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
        features = np.dstack((resized(image, box), own, _distance(own), cv2.resize(neighbor, (SIDE, SIDE))))
        result.append(Patch(i, box, masks[i], features))
    return result


@torch.inference_mode()
def adjust(raw: dict, rgb: np.ndarray, head: Refinement, mode: str) -> int:
    """Update only selected native mask pixels in place. Retain every box and score on the GPU."""
    indices = torch.where((raw["labels"] == 0) & (raw["scores"].float() >= SCORE))[0]
    if not len(indices):
        return 0
    masks = raw["masks"].index_select(0, indices)[:, 0].contiguous().cpu().numpy().view(np.uint8)
    scores = raw["scores"][indices].float().cpu().numpy()
    patches = native_patches(rgb, masks, scores, mode == "rival")
    delta = corrections(head, mode, patches)
    positions = indices.tolist()
    for p, d in zip(patches, delta):
        revised = paste(p, d)
        x, y, r, b = p.box
        raw["masks"][positions[p.index], 0, y:b, x:r].copy_(torch.from_numpy(revised[y:b, x:r]).bool())
    return len(patches)
