"""Native-size car evaluation and paired image uncertainty.

Use pycocotools for standard COCO matching + AP. For Boundary AP use the
Cityscapes convention of Cheng et al. CVPR 2021.
For noncrowd instances the overlap is min(instance IoU, inner strip IoU).
See https://arxiv.org/abs/2103.16562 and the authors' boundary-iou-api.
"""
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .encoding import pack_mask
from .subsets import decode


def prepare(doc: dict) -> dict:
    """Compress native masks once and cache their independently eroded strips."""
    gt = {**doc, "annotations":[]}
    seen = set()
    if [c["id"] for c in gt["categories"]] != [1]:
        raise ValueError("Expected the car class alone")
    for ann in doc["annotations"]:
        full,strip = pack_mask(decode(ann))
        if ann["id"] <= 0 or ann["id"] in seen or ann["area"] != int(mu.area(full)):
            raise ValueError("Duplicate, zero ID or inconsistent mask area")
        seen.add(ann["id"])
        gt["annotations"].append({**ann, "segmentation":full, "inner_strip":strip})
    return gt


class BoundaryEval(COCOeval):
    """Only change the overlap matrix, preserving COCO crowd matching and sorting."""

    def computeIoU(self, imgId: int, catId: int) -> np.ndarray | list:
        """Sort detections stably in exactly the same order as COCOeval."""
        common = super().computeIoU(imgId,catId)
        if not np.size(common):
            return common
        gt = self._gts[imgId,catId]
        dt = sorted(self._dts[imgId,catId],key=lambda d:-d["score"])[:self.params.maxDets[-1]]
        crowd = [int(g["iscrowd"]) for g in gt]
        strip = mu.iou([d["inner_strip"] for d in dt],[g["inner_strip"] for g in gt],crowd)
        return np.where(np.array(crowd)[None,:],common,np.minimum(common,strip))


def _as_coco(doc: dict) -> COCO:
    """Convert already formatted, in-memory annotations to pycocotools."""
    obj = COCO()
    obj.dataset = doc
    obj.createIndex()
    return obj


def _block(im: dict | None) -> dict:
    """Keep only sufficient statistics for all-area, single-class AP."""
    if im is None:
        zero = np.zeros((10,0),dtype=bool)
        return {"scores":np.zeros(0), "tp":zero, "fp":zero, "n":0}
    valid = ~im["dtIgnore"].astype(bool)
    hits = im["dtMatches"]>0
    return {"scores":np.asarray(im["dtScores"]), "tp":hits&valid, "fp":~hits&valid,
            "n":int((im["gtIgnore"]==0).sum())}


def fixed_point(blocks: list[dict]) -> dict:
    """Compute micro P, R and F1 from score>=.40 at the .50 IoU level."""
    tp = sum(int(b["tp"][0,b["scores"]>=.4].sum()) for b in blocks)
    fp = sum(int(b["fp"][0,b["scores"]>=.4].sum()) for b in blocks)
    fn = sum(b["n"] for b in blocks)-tp
    return {"TP":tp,"FP":fp,"FN":fn,
            "precision":tp/max(tp+fp,1),"recall":tp/max(tp+fn,1),"F1":(2*tp)/max(2*tp+fp+fn,1)}


RECALL = np.linspace(0,1,101)


def ap_from_images(blocks: list[dict]) -> float:
    """Exact single-class COCO interpolation for a list of image draws, duplicates allowed."""
    total = sum(b["n"] for b in blocks)
    if total==0:
        return float("nan")
    scores = np.concatenate([b["scores"] for b in blocks])
    if not scores.size:
        return 0.0
    idx = np.argsort(-scores,kind="mergesort")
    tp = np.concatenate([b["tp"] for b in blocks],axis=1)[:,idx].cumsum(axis=1,dtype=float)
    fp = np.concatenate([b["fp"] for b in blocks],axis=1)[:,idx].cumsum(axis=1,dtype=float)
    precision = tp/(tp+fp+np.spacing(1))
    # Monotone precision envelope, with a sentinel for unreachable recalls.
    precision = np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
    precision = np.pad(precision,((0,0),(0,1)))
    indices = np.stack([np.searchsorted(row,RECALL,side="left") for row in tp/total])
    return float(np.take_along_axis(precision,indices,axis=1).mean())


def evaluate(gt: dict, predictions: list[dict], kind: str, groups: dict[str,list[int]]) -> tuple[dict,dict]:
    """Match once on all images, then run stock accumulation on each image group.

    All object annotations in each chosen image are retained. The subset
    calculation masks unselected image slots, keeping COCO's original indexing.
    """
    if kind not in ("box","mask","boundary"):
        raise ValueError(kind)
    im_ids = {im["id"] for im in gt["images"]}
    items = []
    for i,d in enumerate(predictions):
        if d["category_id"]!=1 or d["image_id"] not in im_ids:
            raise ValueError("Invalid class or image ID")
        area = d["bbox"][2]*d["bbox"][3] if kind=="box" else int(mu.area(d["segmentation"]))
        items.append({**d,"iscrowd":0,"id":i+1,"area":area})
    evaluator = BoundaryEval if kind=="boundary" else COCOeval
    out = {}
    with redirect_stdout(StringIO()):
        truth = _as_coco({**gt,"annotations":[x.copy() for x in gt["annotations"]]})
        predicted = _as_coco({**gt,"annotations":items})
        e = evaluator(truth,predicted,"bbox" if kind=="box" else "segm")
        e.evaluate()
        raw = e.evalImgs
        ids = list(map(int,e.params.imgIds))
        if len(raw)!=len(ids)*len(e.params.areaRng) or e.params.maxDets!=[1,10,100]:
            raise ValueError("Expected all areas, one class, maxDets=100")
        blocks = {i:_block(b) for i,b in zip(ids,raw[:len(ids)])}
        for name,roi in groups.items():
            subset = set(roi)
            if not subset or len(subset)!=len(roi) or not subset.issubset(im_ids):
                raise ValueError("Invalid evaluation subset")
            e.evalImgs = [b if b is not None and b["image_id"] in subset else None for b in raw]
            e.accumulate()
            e.summarize()
            rows = [blocks[i] for i in ids if i in subset]
            ap = float(e.stats[0])
            if not np.isclose(ap,ap_from_images(rows),atol=1e-10,rtol=0):
                raise ArithmeticError("Image bootstrap formula did not reproduce COCO AP")
            out[name] = {"images":len(rows),"positives":sum(b["n"] for b in rows),"AP":ap,
                         "AP50":float(e.stats[1]),"AP75":float(e.stats[2]),**fixed_point(rows)}
    return out,blocks


def contrasts(observed: dict, simulated: dict) -> dict:
    """Paired model contrasts. Values and intervals are in proportions."""
    out = {}
    for a,b in (("D","C"),("D","B"),("C","B")):
        if a not in observed or b not in observed:
            continue
        delta = np.asarray(simulated[a])-np.asarray(simulated[b])
        if not np.isfinite(delta).all():
            raise ArithmeticError("Undefined bootstrap observation")
        out[a+"-"+b] = {"estimate":float(observed[a]-observed[b]),
                        "interval":np.percentile(delta,[2.5,97.5]).tolist(),"draws":len(delta)}
    return out


def bootstrap(arms: dict[str,dict], subset: list[int], draws: int=1000, seed: int=1217) -> dict:
    """Use identical ordered draws of whole images for each model, keeping within-image dependence."""
    rng = np.random.default_rng(seed)
    if not arms or not subset or draws<1:
        raise ValueError("Need nonempty paired draws")
    populations = [[blocks[i]["n"] for i in sorted(subset)] for blocks in arms.values()]
    if any(p!=populations[0] for p in populations) or not sum(populations[0]):
        raise ValueError("Expected identical ground truth with at least one positive")
    # All-empty resamples have undefined AP. Redraw such samples jointly.
    # The primary subset consists exclusively of images containing adjacent cars.
    ordered = np.array(sorted(subset))
    counts = np.asarray(populations[0])
    ix = rng.integers(len(subset),size=(draws,len(subset)))
    bad = counts[ix].sum(1)==0
    while bad.any():
        ix[bad] = rng.integers(len(subset),size=(int(bad.sum()),len(subset)))
        bad = counts[ix].sum(1)==0
    sample = ordered[ix]
    actual,replicated = {},{}
    for lab,blocks in arms.items():
        actual[lab] = ap_from_images([blocks[i] for i in sorted(subset)])
        replicated[lab] = [ap_from_images([blocks[i] for i in ids]) for ids in sample]
    return contrasts(actual,replicated)

