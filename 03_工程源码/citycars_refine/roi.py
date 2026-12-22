# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Image-only refinement regions with an explicit boundary prior and an optional neighbour channel."""
from dataclasses import dataclass

import cv2
import numpy as np
from pycocotools import mask as mu
from scipy.optimize import linear_sum_assignment

from citycars_lab.encoding import pack_mask
from citycars_lab.subsets import decode

SIDE = 128
SCORE = .20
DUPLICATE = .60


@dataclass
class Patch:
    """Index of an unmodified detection, xyxy crop, full-resolution mask and 6 uint8 input planes."""
    index: int
    box: tuple[int, int, int, int]
    mask: np.ndarray
    features: np.ndarray


def resized(image: np.ndarray, box: tuple[int, int, int, int], binary: bool = False) -> np.ndarray:
    """Sample a patch at the common grid, with hard labels only for training masks."""
    x, y, r, b = box
    mode = cv2.INTER_NEAREST_EXACT if binary else (cv2.INTER_AREA if min(r-x, b-y) > SIDE else cv2.INTER_LINEAR)
    return cv2.resize(image[y:b, x:r], (SIDE, SIDE), interpolation=mode)


def _distance(mask: np.ndarray) -> np.ndarray:
    """Encode signed distance, rounded to eighths of an ROI pixel with zero at 128."""
    fg = (mask > 127).astype(np.uint8)
    d = cv2.distanceTransform(fg, cv2.DIST_L2, 3) - cv2.distanceTransform(1 - fg, cv2.DIST_L2, 3)
    return np.rint(np.clip(d, -15.875, 15.875)*8 + 128).astype(np.uint8)


def candidates(rgb: np.ndarray, predictions: list[dict]) -> list[Patch]:
    """Select predicted masks for refinement; pass through every other prediction unchanged."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected native uint8 RGB image")
    height, width = rgb.shape[:2]
    active = {}
    for i, det in enumerate(predictions):
        if det["score"] < SCORE or int(mu.area(det["segmentation"])) < 9:
            continue
        mask = decode(det)
        if mask.shape != (height, width):
            raise ValueError("Inconsistent image and mask shapes")
        x, y, w, h = cv2.boundingRect(mask)
        if min(w, h) >= 3:
            active[i] = (mask, (x, y, x+w, y+h))
    if not active:
        return []
    # Suppress only duplicate evidence, never remove the detections themselves.
    rles = [predictions[i]["segmentation"] for i in active]
    position = {idx: pos for pos, idx in enumerate(active)}
    common = mu.iou(rles, rles, [0]*len(active))
    regions = []
    for i, (mask, (x, y, r, b)) in active.items():
        # Include context on either side, especially where thin objects were undersegmented.
        dx = max(7, round((r-x)*.20))
        dy = max(7, round((b-y)*.20))
        x, y, r, b = max(0, x-dx), max(0, y-dy), min(width, r+dx), min(height, b+dy)
        box = (x, y, r, b)
        neighbor = np.zeros((b-y, r-x), dtype=np.uint8)
        for j, (other, (xj, yj, rj, bj)) in active.items():
            if i == j or xj >= r or yj >= b or rj <= x or bj <= y:
                continue
            if common[position[i], position[j]] >= DUPLICATE:
                continue
            strength = np.uint8(round(255 * predictions[j]["score"]))
            np.maximum(neighbor, strength * other[y:b, x:r], out=neighbor)
        own = cv2.resize(mask[y:b, x:r]*255, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
        features = np.dstack((resized(rgb, box), own, _distance(own), cv2.resize(neighbor, (SIDE, SIDE))))
        regions.append(Patch(i, box, mask, features))
    return regions


def assign(objects: list[dict], predictions: list[dict], patches: list[Patch]) -> dict[int, dict]:
    """One-to-one train association. Never call this routine to select inference regions."""
    objects = [o for o in objects if not o["iscrowd"]]
    if not patches or not objects:
        return {}
    pred = [predictions[p.index]["segmentation"] for p in patches]
    truth = [obj["segmentation"] for obj in objects]
    overlap = mu.iou(pred, truth, [0]*len(truth))
    # Maximize valid match count, then IoU with a confidence bonus for higher-ranked queries.
    scores = np.asarray([predictions[p.index]["score"] for p in patches])[:, None]
    ok = overlap >= .30
    ii, jj = linear_sum_assignment(ok*(overlap + .5*scores + 2.*min(overlap.shape) + 1.), maximize=True)
    return {patches[i].index: objects[j] for i, j in zip(ii, jj) if ok[i, j]}


def paste(patch: Patch, delta: np.ndarray) -> np.ndarray:
    """Apply a predicted logit correction to the exact native coarse mask, including image borders."""
    if delta.shape != (SIDE, SIDE) or not np.isfinite(delta).all():
        raise ValueError("Expected finite residuals on the refinement grid")
    x, y, r, b = patch.box
    out = patch.mask.copy()
    dist = (patch.features[..., 4].astype(np.float32) - 128.) / 32.
    prior = cv2.resize(dist, (r-x, b-y), interpolation=cv2.INTER_LINEAR)
    # Force the native sign back after the round trip. With zero residual the output is bit exact.
    base = np.maximum(np.abs(prior), .125) * np.where(out[y:b, x:r] > 0, 1., -1.).astype(np.float32)
    delta_native = cv2.resize(delta.astype(np.float32), (r-x, b-y), interpolation=cv2.INTER_LINEAR)
    out[y:b, x:r] = (base + delta_native) > 0
    return out


def update(predictions: list[dict], patches: list[Patch], outputs: np.ndarray) -> list[dict]:
    """Retain all scores, boxes and unselected masks. Regenerate boundary strips from native masks."""
    if len(outputs) != len(patches):
        raise ValueError("Unmatched output count")
    rows = list(predictions)
    for p, delta in zip(patches, outputs):
        full, strip = pack_mask(paste(p, delta))
        rows[p.index] = {**predictions[p.index], "segmentation": full, "inner_strip": strip}
    return rows
