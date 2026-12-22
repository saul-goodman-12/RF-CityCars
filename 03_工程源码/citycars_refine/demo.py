# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Local one-image RF-DETR demo. Input is an RGB image only. Never contact a remote API."""
import argparse
import datetime as dt
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from .data import dataset
from .lock import verify
from .native import adjust
from .plans import RUN, fresh, sha, write
from .predict import Detector
from .train_head import load_head

COLORS = ((0, 200, 162), (255, 157, 71), (89, 169, 255), (255, 111, 159), (247, 210, 70),
          (169, 144, 242), (78, 220, 232))


def paint(image: np.ndarray, raw: dict, indexes: list[int]) -> np.ndarray:
    """Use the same colors for the same model queries in both outputs."""
    canvas = image.copy()
    scale = max(.4, min(1., image.shape[1]/2200))
    thickness = max(1, round(scale*2))
    for j in reversed(range(len(indexes))):
        idx = indexes[j]
        m = raw["masks"][idx, 0].cpu().numpy().view(np.uint8)
        c = COLORS[j % len(COLORS)]
        hit = m.astype(bool)
        canvas[hit] = (.76*canvas[hit] + .24*np.asarray(c)).astype(np.uint8)
        outline = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(canvas, outline, -1, c, thickness, cv2.LINE_AA)
    for j, idx in enumerate(indexes):
        x, y = raw["boxes"][idx, :2].round().long().tolist()
        text = f"car {float(raw['scores'][idx]):.2f}"
        pt = (max(x, 0), max(24, y-3))
        cv2.putText(canvas, text, pt, cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 20, 28), thickness+3, cv2.LINE_AA)
        cv2.putText(canvas, text, pt, cv2.FONT_HERSHEY_SIMPLEX, scale, COLORS[j % len(COLORS)], thickness, cv2.LINE_AA)
    return canvas


def run(image: Path | None = None, head_name: str | None = None, threshold: float = .4) -> Path:
    """If no image is supplied, use preselected development frame 610, not a held-out frame."""
    if not .0 <= threshold <= 1.:
        raise ValueError("Invalid display threshold")
    if image is None:
        folder, doc = dataset("valid")
        image = folder / next(x["file_name"] for x in doc["images"] if x["id"] == 610)
    if head_name is None:
        head_name = verify()["primary"].split("-")[0]
    if not head_name.isalnum():
        raise ValueError("Invalid model ID")
    with Image.open(image) as original:
        rgb = ImageOps.exif_transpose(original).convert("RGB")
    if rgb.width*rgb.height > 4_194_304:
        rgb.thumbnail((2048, 1536), Image.Resampling.LANCZOS)
    arr = np.asarray(rgb)
    cv2.setNumThreads(1)
    detector = Detector("B42")
    head, info = load_head(RUN / head_name, torch.device("cuda"))
    if info["train"]["weights_sha256"] != detector.digest:
        raise ValueError("The base detector differs from the one used in training")
    with torch.inference_mode():
        raw = detector.raw(rgb)
        idx = torch.where((raw["labels"] == 0) & (raw["scores"].float() >= threshold))[0].tolist()
        before = paint(arr, raw, idx)
        boxes, scores = raw["boxes"].clone(), raw["scores"].clone()
        revised = adjust(raw, arr, head, info["mode"])
        if not torch.equal(boxes, raw["boxes"]) or not torch.equal(scores, raw["scores"]):
            raise ValueError("Demo unexpectedly changed detections")
        after = paint(arr, raw, idx)
    out = fresh("demo_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    Image.fromarray(before).save(out / "before.png")
    Image.fromarray(after).save(out / "after.png")
    write(out / "demo.json", {"image": image.name, "file_sha256": sha(image), "size": rgb.size,
              "display_threshold": threshold, "shown": len(idx), "selected_for_refinement": revised,
              "head": head_name, "head_sha256": info["best_sha256"], "base_sha256": detector.digest,
              "scores_boxes_unchanged": True, "changed_render_pixels": int((before != after).any(2).sum())})
    print(f"Displayed {len(idx)} car masks at >= {threshold}. Same candidates in both images.")
    print("Demo:", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path)
    p.add_argument("--head-name")
    p.add_argument("--threshold", type=float, default=.4, help="For visualization only")
    run(**vars(p.parse_args()))
