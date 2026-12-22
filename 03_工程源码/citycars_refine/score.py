# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Evaluate unfiltered car predictions, size groups, adjacency, and paired uncertainty on one split."""
import argparse
import csv
import json
import re
import time
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mu
from pycocotools.cocoeval import COCOeval

from citycars_lab.geometry import pairs
from citycars_lab.metrics import _as_coco, evaluate, prepare
from citycars_lab.pair_metrics import calculate, group_by_image
from citycars_lab.subsets import gt_small
from .comparisons import pair_summary, paired_ap
from .data import cache_rows, dataset
from .plans import LABELS, RUN, fresh, read, sha, write


def adjacency(gt: dict) -> list[dict]:
    """Use GT only, including zero-car images. No model is involved in subset membership."""
    lookup = group_by_image(gt["annotations"])
    result = []
    for image in gt["images"]:
        objects = [o for o in lookup[image["id"]] if not o["iscrowd"]]
        ids = [a["id"] for a in objects]
        links = [[ids[i], ids[j]] for i, j in pairs(gt_small(objects))]
        result.append({"image_id": image["id"], "file": image["file_name"], "cars": len(ids), "pairs": links})
    return result


def size_ap(gt: dict, pred: list[dict], overall: float) -> dict:
    """COCO mask area ranges on native images with the mask area for both DT and GT."""
    items = [{**x, "id": i+1, "area": int(mu.area(x["segmentation"])), "iscrowd": 0}
             for i, x in enumerate(pred)]
    with redirect_stdout(StringIO()):
        truth = _as_coco({**gt, "annotations": [dict(x) for x in gt["annotations"]]})
        result = _as_coco({**gt, "annotations": items})
        e = COCOeval(truth, result, "segm")
        e.evaluate()
        e.accumulate()
        e.summarize()
    if not np.isclose(e.stats[0], overall, rtol=0, atol=1e-9):
        raise ArithmeticError("Size evaluation changed the overall mask AP")
    return {s: float(e.stats[j]) for j, s in enumerate(("small", "medium", "large"), start=3)}


def evaluate_predictions(gt: dict, pred: list[dict], groups: dict[str, list[int]]) -> tuple[dict, dict]:
    """Compute ordinary COCO AP and boundary AP under identical ordering and matching conventions."""
    stats, blocks = {k: {} for k in groups}, {}
    for kind in ("box", "mask", "boundary"):
        values, raw = evaluate(gt, pred, kind, groups)
        for group, result in values.items():
            stats[group][kind] = result
        if kind != "box":
            blocks[kind] = raw
    stats["sizes"] = size_ap(gt, pred, stats["all"]["mask"]["AP"])
    return stats, blocks


def write_scores(path: Path, stats: dict) -> None:
    """Preserve raw fractional AP in JSON and convenient AP points in the spreadsheet."""
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "scope", "kind", "frames", "cars", "AP_pts", "AP50_pts", "AP75_pts",
                    "precision_pct", "recall_pct", "F1_pct", "TP", "FP", "FN"])
        for lab, model in stats.items():
            for scope in ("all", "adjacent"):
                for kind, x in model[scope].items():
                    w.writerow([lab, scope, kind, x["images"], x["positives"],
                                *(round(100*x[k], 6) for k in ("AP", "AP50", "AP75", "precision", "recall", "F1")),
                                x["TP"], x["FP"], x["FN"]])


def score(split: str, folders: dict[str, str], dest: str, draws: int = 0, diagnostics: bool = True) -> dict:
    """Pair models by image ID and annotation hash, not by the order of successful detections."""
    if split not in ("valid", "confirm") or len(folders) < 2 or draws < 0:
        raise ValueError("Scoring needs at least two models on a complete evaluation split")
    if any(not re.fullmatch("[a-zA-Z0-9_]+", s) for s in [*folders, *folders.values()]):
        raise ValueError("Use unique alphanumeric model and cache IDs")
    if len(set(folders.values())) != len(folders):
        raise ValueError("Duplicate prediction sources")
    if split == "confirm":
        from .lock import verify_score
        verify_score(folders, draws)
    folder, doc = dataset(split)
    out = fresh(dest)
    start = time.monotonic()
    cv2.setNumThreads(1)
    gt = prepare(doc)
    locked = adjacency(gt)
    write(out / "adjacency.json", locked)
    groups = {"all": [r["image_id"] for r in locked],
              "adjacent": [r["image_id"] for r in locked if r["pairs"]]}
    if split == "valid" and (len(groups["adjacent"]) != 82 or sum(len(r["pairs"]) for r in locked) != 961):
        raise ValueError("Unexpected development adjacency")
    stats, preds, meta = {}, {}, {}
    blocks = {"boundary": {}, "mask": {}}
    for name, loc in folders.items():
        cache = RUN / loc
        records = cache_rows(cache, split, doc)
        meta[name] = read(cache / "meta.json")
        if meta[name].get("preview"):
            raise ValueError("Preview scores cannot be combined with full split scores")
        preds[name] = [x for row in records for x in row["predictions"]]
        result, items = evaluate_predictions(gt, preds[name], groups)
        stats[name] = result
        for kind in blocks:
            blocks[kind][name] = items[kind]
        print(name, "All mask / adjacent Boundary AP points",
              round(100*result["all"]["mask"]["AP"], 4), round(100*result["adjacent"]["boundary"]["AP"], 4),
              flush=True)
    write_scores(out / "scores.csv", stats)
    summary = {"split": split, "folders": folders, "models": stats, "metadata": meta,
               "annotations_sha256": sha(folder / LABELS), "adjacency_sha256": sha(out / "adjacency.json"),
               "pairs": {}, "intervals": {}, "draws": draws,
               "evaluator": {f.name: sha(f) for f in (Path(__file__), Path(__file__).with_name("comparisons.py"))}}
    if diagnostics:
        records = calculate(gt, preds, locked)
        with (out / "pairs.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for record in records:
                # The inherited B/C/D-only common flag is irrelevant. Compute each intersection independently.
                record.pop("common", None)
                f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        for a, b in combinations(stats, 2):
            summary["pairs"][f"{b}-{a}"] = pair_summary(records, a, b, draws or 1000)
        print("Evaluated", len(records), "pairs on", len(groups["adjacent"]), "images", flush=True)
    if draws:
        for kind, scope in [("boundary", "adjacent"), ("mask", "all")]:
            summary["intervals"][kind + "_" + scope] = paired_ap(blocks[kind], groups[scope], draws)
            print(f"Paired {kind} on {scope}, {draws} draws", flush=True)
    summary["seconds"] = time.monotonic()-start
    write(out / "results.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("valid", "confirm"))
    p.add_argument("dest")
    p.add_argument("models", nargs="+", help="Pairs of label=prediction_folder")
    p.add_argument("--draws", type=int, default=0)
    args = p.parse_args()
    table = dict(x.split("=", 1) for x in args.models)
    if len(table) != len(args.models):
        p.error("Duplicate model labels")
    score(args.split, table, args.dest, args.draws)
