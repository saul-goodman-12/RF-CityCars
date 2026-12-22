"""Geometry and diagnostic metrics, kept independent of the training implementation.

For boundary AP use the Cityscapes 0.5% convention of Cheng et al., CVPR 2021.
The local two-car metrics are explicitly non-standard and evaluated separately.
"""
from itertools import combinations
from math import hypot

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def grid384(mask: np.ndarray) -> np.ndarray:
    """Map each 384-square pixel centre to the corresponding source pixel."""
    h, w = mask.shape
    centres = 2 * np.arange(384) + 1
    return mask[np.ix_(centres * h // 768, centres * w // 768)]


def boundary(mask: np.ndarray) -> np.ndarray:
    """Return an inner strip by 3x3 binary erosion, with exterior as zero."""
    steps = max(1, int(round(hypot(*mask.shape) * .005)))
    a = np.ascontiguousarray(mask, dtype=np.uint8)
    eroded = cv2.erode(a, np.ones((3, 3),np.uint8), iterations=steps, borderType=cv2.BORDER_CONSTANT,
                       borderValue=0)
    return a - eroded


def disk(r: int) -> np.ndarray:
    """Integer Euclidean disk kernel."""
    y,x = np.ogrid[-r:r+1,-r:r+1]
    return (x*x + y*y <= r*r).astype(np.uint8)


def pairs(masks: np.ndarray) -> dict[tuple[int,int], np.ndarray]:
    """Return once per independent unordered pair, with both facing bands nonempty."""
    rings, covers = [], []
    for m in masks:
        a = np.ascontiguousarray(m, dtype=np.uint8)
        eroded = cv2.erode(a, disk(2), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        rings.append(cv2.dilate(a,disk(2)) - eroded)
        covers.append(cv2.dilate(a,disk(4)))
    result = {}
    for i,j in combinations(range(len(masks)), 2):
        left = cv2.bitwise_and(rings[i], covers[j])
        if cv2.countNonZero(left):
            right = cv2.bitwise_and(rings[j], covers[i])
            if cv2.countNonZero(right):
                result[(i,j)] = (left | right).astype(bool)
    return result


def match(iou: np.ndarray, scores: np.ndarray) -> dict[int,int]:
    """Maximize match count then total IoU at score >= .4 and mask IoU >= .5.

    Input matrix has predictions in rows, noncrowd ground truths in columns.
    Returns ground-truth indices mapped to unique prediction indices.
    """
    if not iou.size:
        return {}
    ok = (iou >= .5) & (scores[:, None] >= .4)
    utility = ok * (1.0 + min(iou.shape) + iou)
    r,c = linear_sum_assignment(utility, maximize=True)
    return {int(j): int(i) for i,j in zip(r,c) if ok[i,j]}


def cross_error(gt: np.ndarray, pred: np.ndarray, region: np.ndarray) -> float:
    """Fraction of changed binary labels over 2 instances x pixels in their facing union."""
    return float(np.mean(gt[:, region] != pred[:, region]))

