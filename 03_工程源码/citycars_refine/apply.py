# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Predict residuals for full images using only a fixed RGB image and the detector output cache."""
import argparse
import json
import re
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .data import cache_rows, dataset
from .head import Refinement, inputs
from .plans import RUN, fresh, read, sha, write
from .roi import SIDE, Patch, candidates, update
from .train_head import load_head


@torch.inference_mode()
def corrections(net: Refinement, mode: str, patches: list[Patch], batch: int = 32) -> np.ndarray:
    """Evaluate each retained region once. No scores or targets enter the trained network."""
    if not patches:
        return np.empty((0, SIDE, SIDE), np.float32)
    x = torch.from_numpy(np.stack([p.features for p in patches])).to("cuda").permute(0, 3, 1, 2)
    delta = []
    for raw in x.split(batch):
        z, _ = inputs(raw, mode)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta.append(net(z.contiguous(memory_format=torch.channels_last)))
    return torch.cat(delta).cpu().numpy()


def fixed_detections(before: list[dict], after: list[dict]) -> None:
    """Detect accidental filtering, re-ranking or altered boxes, including empty frames."""
    if len(before) != len(after):
        raise ValueError("A detection was lost or added")
    for p, q in zip(before, after):
        if any(p[k] != q[k] for k in ("image_id", "category_id", "score", "bbox")):
            raise ValueError("A reference detection changed")


def refine(split: str, base: str, mapping: dict[str, str]) -> None:
    """Reuse identical regions across all ablations and write fully independent COCO-format predictions."""
    if split not in ("valid", "confirm") or not mapping:
        raise ValueError("Use a nonempty set of heads on valid or confirm")
    if not all(re.fullmatch("[a-zA-Z0-9_]+", n) for n in [base, *mapping, *mapping.values()]):
        raise ValueError("Invalid cache name")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Distinct prediction paths required")
    if split == "confirm":
        from .lock import verify_heads
        verify_heads(base, mapping)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    folder, doc = dataset(split)
    meta = read(RUN / base / "meta.json")
    pred = cache_rows(RUN / base, split, doc)
    if meta["preview"] or meta["model"] != "B42":
        raise ValueError("This protocol requires B42 full-frame predictions")
    heads = {key: load_head(RUN / key, torch.device("cuda")) for key in mapping}
    for name, (_, info) in heads.items():
        if info["preview"] or info["train"]["weights_sha256"] != meta["weights_sha256"]:
            raise ValueError(f"Mismatched training or incomplete head {name}")
    dirs = {k: fresh(dest) for k, dest in mapping.items()}
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    overhead, timing = [], {k: [] for k in heads}
    touched = 0
    with ExitStack() as stack:
        files = {k: stack.enter_context((d / "predictions.partial").open("x", encoding="utf8", newline="\n"))
                 for k, d in dirs.items()}
        for i, (im, row) in enumerate(zip(doc["images"], pred), 1):
            with Image.open(folder / im["file_name"]) as f:
                rgb = np.asarray(f.convert("RGB"))
            tick = time.perf_counter()
            patches = candidates(rgb, row["predictions"])
            touched += len(patches)
            overhead.append(time.perf_counter() - tick)
            for name, (net, info) in heads.items():
                tick = time.perf_counter()
                change = corrections(net, info["mode"], patches)
                revised = update(row["predictions"], patches, change)
                timing[name].append(time.perf_counter() - tick + overhead[-1])
                fixed_detections(row["predictions"], revised)
                data = {"image_id": im["id"], "predictions": revised}
                files[name].write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
            if i % 25 == 0:
                print(i, "frames,", touched, "regions shared by", list(heads),
                      "seconds", round(time.perf_counter()-start, 1), flush=True)
    for name, (_, info) in heads.items():
        out = dirs[name]
        path = out / "predictions.jsonl"
        (out / "predictions.partial").replace(path)
        times = 1000*np.array(timing[name][5:])
        data = {"split": split, "frames": len(pred), "preview": False, "count": meta["count"],
                "source_cache": base, "base_predictions_sha256": meta["predictions_sha256"], "model": name,
                "mode": info["mode"], "seed": info["seed"], "head_sha256": info["best_sha256"],
                "weights_sha256": meta["weights_sha256"], "predictions_sha256": sha(path),
                "script_sha256": sha(Path(__file__)), "fixed_boxes_and_scores": True, "refined": touched,
                "median_refine_ms": float(np.median(times)), "p95_refine_ms": float(np.percentile(times, 95)),
                "timing": "RLE decode of selected masks, patch extraction, correction, encoding. Excludes PNG, base and JSON."}
        write(out / "meta.json", data)
        cache_rows(out, split, doc)
        print("Verified", name, "fixed detections", data["count"], "refined", touched, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("valid", "confirm"))
    p.add_argument("base")
    p.add_argument("heads", nargs="+", help="head_folder=output_folder")
    args = p.parse_args()
    table = dict(x.split("=", 1) for x in args.heads)
    if len(table) != len(args.heads):
        p.error("Duplicate head names")
    refine(args.split, args.base, table)
