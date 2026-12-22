# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Split isolation and lossless prediction files. Ground truth is never an inference input."""
import json
import math
from pathlib import Path

from .plans import LABELS, MAIN, RUN, read, sha

EXPECTED = {"train": "b6a9c2ac3323bd46c34fa97576115f9bff70e50fa3148e84fc83450e88f57ad4",
            "valid": "8669461c36ef0efe9d876ff3e6a194402d9571bba294efdfd8bd2ac333923f94"}


def verify_images(doc: dict, forbidden: set[str]) -> None:
    """Require a single category, distinct paths, unique IDs and no pre-existing frames."""
    files = [im["file_name"].casefold() for im in doc["images"]]
    ids = [im["id"] for im in doc["images"]]
    if (not files or len(files) != len(set(files)) or len(set(ids)) != len(ids)
            or any(Path(p).name != p or not p.endswith(".png") for p in files)):
        raise ValueError("Unsafe or repeated image")
    if not set(files).isdisjoint(x.casefold() for x in forbidden):
        raise ValueError("Image overlap between splits")
    if [(c["name"], c["id"]) for c in doc["categories"]] != [("car", 1)]:
        raise ValueError("Unexpected class mapping")
    unique = set(ids)
    if any(a["category_id"] != 1 or a["image_id"] not in unique for a in doc["annotations"]):
        raise ValueError("Invalid annotation reference")


def dataset(split: str) -> tuple[Path, dict]:
    """Check split membership before reading any pixels. The previous test is excluded."""
    if split not in ("train", "valid", "confirm"):
        raise ValueError("Expected train / valid / confirm")
    meta = read(MAIN / "manifest.json")["splits"]
    forbidden = {p for s, rec in meta.items() if s != split for p in rec["files"]}
    folder = MAIN / split
    if split == "confirm":
        folder = RUN / split
        proof = read(folder / "proof.json")
        if proof["lock"] != sha(RUN / "lock.json"):
            raise ValueError("Inconsistent holdout lock")
        expected = proof["labels_sha256"]
    else:
        expected = EXPECTED[split]
    if sha(folder / LABELS) != expected:
        raise ValueError(f"Changed {split} labels")
    doc = read(folder / LABELS)
    verify_images(doc, forbidden)
    if len(doc["images"]) != {"train": 600, "valid": 100, "confirm": 300}[split]:
        raise ValueError(f"Wrong {split} size")
    if split != "confirm" and [r["file_name"] for r in doc["images"]] != meta[split]["files"]:
        raise ValueError("Unexpected order")
    if not all((x["height"], x["width"]) == (1024, 2048) for x in doc["images"]):
        raise ValueError("Native Cityscapes images required")
    return folder, doc


def read_rows(path: Path, ids: list[int]) -> list[dict]:
    """Preserve the order and empty frames. Reject truncated files and false associations."""
    with path.open(encoding="utf8") as f:
        rows = [json.loads(s) for s in f]
    if [r["image_id"] for r in rows] != ids or len(set(ids)) != len(ids):
        raise ValueError("Prediction image IDs changed")
    for row in rows:
        if len(row["predictions"]) > 100:
            raise ValueError("Inconsistent top-k")
        for p in row["predictions"]:
            if p["image_id"] != row["image_id"] or p["category_id"] != 1:
                raise ValueError("Prediction mapped to wrong image or class")
            if not (0 <= p["score"] <= 1 and len(p["bbox"]) == 4 and all(map(math.isfinite, p["bbox"]))):
                raise ValueError("Invalid detection")
    return rows


def cache_rows(folder: Path, split: str, doc: dict) -> list[dict]:
    """Validate the complete inference artifact, not a partial prefix."""
    record = read(folder / "meta.json")
    file = folder / "predictions.jsonl"
    if record["split"] != split or record["predictions_sha256"] != sha(file):
        raise ValueError("Incompatible prediction file")
    if record["frames"] != len(doc["images"]):
        raise ValueError("Incomplete image coverage")
    return read_rows(file, [i["id"] for i in doc["images"]])
