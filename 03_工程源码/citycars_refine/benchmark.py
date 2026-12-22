# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Measure image-to-mask latency in interleaved, synchronized passes and verify the demo path."""
import argparse
import csv
import time

import cv2
import numpy as np
import torch
from PIL import Image

from citycars_lab.predict import serialize
from .data import cache_rows, dataset
from .lock import verify
from .native import adjust
from .plans import RUN, fresh, read, sha, write
from .predict import Detector
from .train_head import load_head


def summarize(rows: list[dict], names: list[str]) -> dict:
    """Report the median, 95th percentile and run medians. Use identical frames for all methods."""
    table = {}
    for name in names:
        subset = [row for row in rows if row["name"] == name]
        ms = [row["ms"] for row in subset]
        reps = sorted({r["rep"] for r in subset})
        keys = [(r["rep"], r["image_id"]) for r in subset]
        expected = [(r["rep"], r["image_id"]) for r in rows if r["name"] == names[0]]
        if keys != expected or not ms or len(keys) != len(set(keys)):
            raise ValueError("Timing populations differ")
        table[name] = {"n": len(ms), "median_ms": float(np.median(ms)), "mean_ms": float(np.mean(ms)),
                       "p95_ms": float(np.percentile(ms, 95)), "reps": len(reps),
                       "rep_medians_ms": [float(np.median([r["ms"] for r in subset if r["rep"] == rep]))
                                          for rep in reps],
                       "peak_allocated_MiB": max(r["peak_allocated_MiB"] for r in subset)}
    return table


@torch.inference_mode()
def benchmark(dest: str, n: int = 50, repeats: int = 3, check: int = 100) -> dict:
    """PIL RGB image in memory to native output tensors, excluding storage, visualization and RLE."""
    plan = verify()
    if not 1 <= n <= 100 or not 1 <= check <= 100 or repeats < 1:
        raise ValueError("Use 1-100 development images and at least one pass")
    cv2.setNumThreads(1)
    folder, doc = dataset("valid")
    out = fresh(dest)
    tag = plan["primary"].split("-")[0]
    head, info = load_head(RUN / tag, torch.device("cuda"))
    detector = Detector("B42")
    if detector.digest != info["train"]["weights_sha256"]:
        raise ValueError("Unpaired head")
    base = cache_rows(RUN / "B_valid", "valid", doc)
    revised = cache_rows(RUN / (tag + "_valid"), "valid", doc)
    same = 0
    for i, im in enumerate(doc["images"][:check]):
        with Image.open(folder / im["file_name"]) as f:
            rgb = f.convert("RGB")
        result = detector.raw(rgb)
        if serialize(result, im["id"], 0, (rgb.height, rgb.width)) != base[i]["predictions"]:
            raise ValueError(f"Base path changed on {im['id']}")
        adjust(result, np.asarray(rgb), head, info["mode"])
        if serialize(result, im["id"], 0, (rgb.height, rgb.width)) != revised[i]["predictions"]:
            raise ValueError(f"Cached and live masks differ on {im['id']}")
        same += 1
        del result
        if (i+1) % 25 == 0:
            print("Cached/live outputs equal on", same, "frames", flush=True)
    names = ["B", tag]
    rows = []
    for rep in range(repeats):
        for i, im in enumerate(doc["images"][:n]):
            with Image.open(folder / im["file_name"]) as f:
                rgb = f.convert("RGB")
            for method in (names if (i+rep) % 2 == 0 else names[::-1]):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tick = time.perf_counter()
                result = detector.raw(rgb)
                amount = 0
                if method != "B":
                    amount = adjust(result, np.asarray(rgb), head, info["mode"])
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - tick) * 1000
                rows.append({"rep": rep+1, "image_id": im["id"], "name": method, "ms": elapsed,
                             "refined": amount, "peak_allocated_MiB": torch.cuda.max_memory_allocated()/2**20})
                del result
        print("Timing pass", rep+1, "complete", flush=True)
    with (out / "times.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"hardware": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "lock": sha(RUN / "lock.json"), "names": names, "checked_frames": same,
              "timed_frames_per_pass": n, "repeats": repeats,
              "scope": "Decoded PIL to GPU masks/boxes/scores, batch 1, synchronized. Includes CPU refinement path. "
                       "Both models kept resident. Alternating order after verification warmup. No display or file I/O.",
              "timings": summarize(rows, names), "source_sha256": sha(out / "times.csv")}
    result["median_change_pct"] = (result["timings"][tag]["median_ms"]/result["timings"]["B"]["median_ms"]-1)*100
    write(out / "result.json", result)
    print(result["timings"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--check", type=int, default=100)
    benchmark(**vars(p.parse_args()))
