# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Build disk-backed 128px train/dev patch arrays. Never prepare supervised patches from the holdout."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mu

from citycars_lab.pair_metrics import group_by_image
from citycars_lab.subsets import decode
from .data import cache_rows, dataset
from .plans import LABELS, RUN, fresh, read, sha, write
from .roi import SCORE, SIDE, assign, candidates, resized


def train_pairs(doc: dict) -> dict:
    """Keep only non-crowd targets. Convert uncompressed RLE before IoU matching."""
    objects = []
    for ann in doc["annotations"]:
        if not ann["iscrowd"]:
            mask = ann["segmentation"]
            obj = dict(ann)
            if isinstance(mask["counts"], list):
                obj["segmentation"] = mu.frPyObjects(mask, *mask["size"])
            objects.append(obj)
    return group_by_image(objects)


def build(split: str, source: str, dest: str) -> None:
    """Selection is by detector only, single-instance GT is used solely to teach the residual and monitor dev IoU."""
    if split not in ("train", "valid"):
        raise ValueError("Supervised patch creation is restricted to train and valid")
    cv2.setNumThreads(1)
    start = time.perf_counter()
    folder, doc = dataset(split)
    images = doc["images"]
    cache = RUN / source
    meta = read(cache / "meta.json")
    if meta["preview"] or meta["model"] != "B42" or meta["split"] != split:
        raise ValueError("Need complete B42 predictions from the same split")
    predictions = cache_rows(cache, split, doc)
    masks = train_pairs(doc)
    out = fresh(dest)
    evidence = []
    count = 0
    eligible = 0
    with (out / "patches.bin").open("xb") as f:
        for i, (im, row) in enumerate(zip(images, predictions), 1):
            with Image.open(folder / im["file_name"]) as picture:
                rgb = np.asarray(picture.convert("RGB"))
            regions = candidates(rgb, row["predictions"])
            eligible += len(regions)
            links = assign(masks[im["id"]], row["predictions"], regions)
            for patch in regions:
                target = links.get(patch.index)
                if target is None:
                    continue
                truth = resized(decode(target), patch.box, binary=True)
                if truth.max() != 1:
                    raise ValueError("Empty matched ROI label")
                pack = np.dstack((patch.features, truth))
                if pack.dtype != np.uint8 or pack.shape != (SIDE, SIDE, 7):
                    raise ValueError("Unexpected patch encoding")
                f.write(pack.tobytes())
                evidence.append({"image_id": im["id"], "pred": patch.index, "gt": target["id"],
                                 "roi": patch.box, "rival": bool(patch.features[..., 5].any())})
                count += 1
            if i % 50 == 0:
                print(split, i, "images", count, "training/development pairs", round(time.perf_counter()-start, 1),
                      flush=True)
    with (out / "pairs.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for e in evidence:
            f.write(json.dumps(e, separators=(",", ":")) + "\n")
    record = {"cache": source, "split": split, "images": len(images), "pairs": count, "side": SIDE,
              "score_threshold": SCORE, "candidates": eligible, "independent_gt": sum(map(len, masks.values())),
              "with_rivals": sum(r["rival"] for r in evidence), "weights_sha256": meta["weights_sha256"],
              "labels_sha256": sha(folder / LABELS), "predictions_sha256": meta["predictions_sha256"],
              "patches_sha256": sha(out / "patches.bin"), "pairs_sha256": sha(out / "pairs.jsonl"),
              "roi_sha256": sha(Path(__file__).with_name("roi.py")), "seconds": time.perf_counter() - start}
    write(out / "meta.json", record)
    print(record, flush=True)


def load(folder: Path, split: str) -> tuple[np.ndarray, dict]:
    """Reject bad cache, changed transformations or a swapped training and validation set."""
    if split not in ("train", "valid"):
        raise ValueError("Unknown supervised split")
    rec = read(folder / "meta.json")
    original, _ = dataset(split)
    arr = folder / "patches.bin"
    if (rec["split"] != split or rec["side"] != SIDE or rec["patches_sha256"] != sha(arr)
            or rec["labels_sha256"] != sha(original / LABELS)
            or rec["roi_sha256"] != sha(Path(__file__).with_name("roi.py"))
            or rec["pairs_sha256"] != sha(folder / "pairs.jsonl")
            or arr.stat().st_size != SIDE * SIDE * 7 * rec["pairs"]):
        raise ValueError("Stale or incomplete supervised patch cache")
    return np.memmap(arr, dtype=np.uint8, mode="r", shape=(rec["pairs"], SIDE, SIDE, 7)), rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "valid"])
    p.add_argument("--source", help="Detector cache name")
    p.add_argument("--dest", help="New patch directory")
    args = p.parse_args()
    build(args.split, args.source or "B_" + args.split, args.dest or "patches_" + args.split)
