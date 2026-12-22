"""Diagnostics on unordered car pairs. These are custom measures, separate from COCO AP."""
from collections import defaultdict

import cv2
import numpy as np
from pycocotools import mask as mu

from .geometry import cross_error, grid384, match, pairs
from .metrics import contrasts
from .subsets import decode, gt_small


def group_by_image(records: list[dict]) -> dict:
    """Preserve the source order of instances and predictions within each image."""
    by_id = defaultdict(list)
    for r in records:
        by_id[r["image_id"]].append(r)
    return by_id


def associate(objects: list[dict], predictions: list[dict]) -> dict[int,int]:
    """Use original mask IoU for a one-to-one score-qualified assignment."""
    if not predictions or not objects:
        return {}
    estimates = [p["segmentation"] for p in predictions]
    labels = [g["segmentation"] for g in objects]
    iou = mu.iou(estimates, labels, [0]*len(labels))
    return match(iou, np.array([p["score"] for p in predictions]))


def calculate(gt: dict, predictions: dict[str,list[dict]], locked: list[dict]) -> list[dict]:
    """Check GT adjacency, then attach matches and errors for each eligible pair."""
    truth = group_by_image(gt["annotations"])
    pred = {k:group_by_image(v) for k,v in predictions.items()}
    data = []
    for entry in locked:
        iid = entry["image_id"]
        objs = [a for a in truth[iid] if not a["iscrowd"]]
        ids = [a["id"] for a in objs]
        masks = gt_small(objs)
        links = pairs(masks)
        if len(objs)!=entry["cars"] or [[ids[i],ids[j]] for i,j in links]!=entry["pairs"]:
            raise ValueError(f"Changed GT pairing: {iid}")
        if not links:
            continue
        matches = {}
        small = {}
        for lab,lookup in pred.items():
            matches[lab] = associate(objs,lookup[iid])
            small[lab] = {i:grid384(decode(lookup[iid][j])) for i,j in matches[lab].items()}
        for (i,j),zone in links.items():
            record = {"image_id":iid,"gt":[ids[i],ids[j]],"pixels":int(zone.sum()),
                      "zone":list(map(int,cv2.boundingRect(zone.view(np.uint8)))),"arms":{}}
            for lab,mapping in matches.items():
                matched = [mapping.get(i),mapping.get(j)]
                n = sum(k is not None for k in matched)
                err = None
                if n==2:
                    est = np.stack([small[lab][i],small[lab][j]])
                    err = cross_error(masks[[i,j]],est,zone)
                record["arms"][lab] = {"count":n,"pred_idx":matched,"error":err}
            record["common"] = all(record["arms"].get(lab,{}).get("count")==2 for lab in "BCD")
            data.append(record)
    return data


def summarize(data: list[dict], draws: int=1000, seed: int=1217) -> dict:
    """Average whole pairs, resampling images jointly to retain dependencies."""
    if not data:
        raise ValueError("No eligible pairs")
    arms = list(data[0]["arms"])
    ids = sorted({r["image_id"] for r in data})
    at = {k:i for i,k in enumerate(ids)}
    ix = np.array([at[r["image_id"]] for r in data])
    support = np.array([r["common"] for r in data],dtype=bool)
    draws_ix = np.random.default_rng(seed).integers(0,len(ids),size=(draws,len(ids)))

    def sample_sum(values: np.ndarray) -> np.ndarray:
        """Per-image totals followed by resampling, with whole images as units."""
        return np.bincount(ix,weights=values,minlength=len(ids))[draws_ix].sum(axis=1)

    total = sample_sum(np.ones(len(data)))
    common_n = sample_sum(support)
    used = common_n>0
    out,recall,recall_draws,error,error_draws = {},{},{},{},{}
    for k in arms:
        found = np.array([r["arms"][k]["count"] for r in data])
        both = found==2
        recall[k] = float(both.mean())
        recall_draws[k] = sample_sum(both)/total
        out[k] = {"both":int(both.sum()),"one":int((found==1).sum()),"neither":int((found==0).sum()),
                  "recall":recall[k],"common_error":None}
        if k in "BCD" and support.any():
            errs = np.array([r["arms"][k]["error"] if r["common"] else 0.0 for r in data])
            error[k] = float(errs[support].mean())
            error_draws[k] = sample_sum(errs)[used]/common_n[used]
            out[k]["common_error"] = error[k]
    return {"pair_images":len(ids),"pairs":len(data),"common_BCD":int(support.sum()),
            "common_images":len(set(ix[support].tolist())), "models":out,
            "recall_delta":contrasts(recall,recall_draws),"error_delta":contrasts(error,error_draws)}

