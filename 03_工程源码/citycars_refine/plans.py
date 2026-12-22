# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Immutable storage and matched-run checks for the second set of experiments."""
import hashlib
import json
import re
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
RUN = PROJECT / "runs" / "citycars_1218"
OLD = PROJECT / "runs" / "citycars_1217"
MAIN = PROJECT / "data" / "citycars_main"
LABELS = "_annotations.coco.json"
KEY = "val/segm_mAP_50_95"


def read(path: Path) -> Any:
    """Read JSON files with or without a BOM."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path) -> str:
    """Compute the exact file digest in bounded memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, data: Any) -> None:
    """Atomically publish a complete record inside the current experiment."""
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf8")
    tmp.replace(path)


def fresh(name: str, folder: Path = RUN) -> Path:
    """Reserve a new directory without reusing old experimental evidence."""
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", name):
        raise ValueError("Unsafe or invalid experiment ID")
    dest = folder / name
    dest.mkdir(exist_ok=False, parents=True)
    return dest


def audit_run(path: Path) -> dict:
    """Check initialization, logged epochs, and best-checkpoint selection."""
    meta, cfg = read(path / "run_summary.json"), read(path / "training_config.json")
    tc, mc = cfg["train_config"], cfg["model_config"]
    rows = [json.loads(s) for s in (path / "history.jsonl").read_text(encoding="utf8").splitlines()]
    if not meta["completed"] or tc["run_test"] or not rows:
        raise ValueError(f"Not an independent completed fit in {path}")
    if [r["epoch"] for r in rows] != list(range(1, tc["epochs"] + 1)):
        raise ValueError("Incomplete epoch history")
    best = read(path / "best.json")
    selected = max(rows, key=lambda r: r[KEY])
    if (best["sha256"] != sha(path / "best.pt") or best["epoch"] != selected["epoch"]
            or best[KEY] != selected[KEY]):
        raise ValueError(f"Invalid best checkpoint or selection in {path}")
    return {"epochs": tc["epochs"], "meta": {k: meta[k] for k in (
        "source_weights_sha256", "initial_model_sha256", "data_sha256", "annotations", "steps")},
        "training": {k: v for k, v in tc.items() if k not in ("output_dir", "dataset_dir")},
        "model": {k: v for k, v in mc.items() if k != "pretrain_weights"},
        "order": [(r["images_seen"], r["images_unique"], r["order_sha256"]) for r in rows]}


def compare_runs(left: Path, right: Path) -> dict:
    """Check matched initialization, data, sample order, recipe, and best checkpoint."""
    base, candidate = audit_run(left), audit_run(right)
    if left.resolve() == right.resolve():
        raise ValueError("Need distinct training runs")
    for key in base:
        if base[key] != candidate[key]:
            raise ValueError(f"Mismatched {key} across training runs")
    return {"left": left.name, "right": right.name, "epochs": base["epochs"], "matched": True,
            "seed": base["training"]["seed"], "steps": base["meta"]["steps"]}
