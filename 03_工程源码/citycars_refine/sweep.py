# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Reproduce capacity-matched ablations. Continue only from validated and completed caches."""
import argparse
import gc
import json
from pathlib import Path

import torch

from .apply import refine
from .data import cache_rows, dataset
from .plans import RUN, read, sha, write
from .score import score
from .train_head import train

PREFIX = {"shape": "Shape", "rgb": "RGB", "rival": "Rival"}


def audit_fit(folder: Path, seed: int, mode: str) -> dict:
    """Recompute the selection rule and verify the complete fit, not just the file names."""
    meta = read(folder / "head.json")
    history = folder / "history.jsonl"
    if (not meta["completed"] or meta["preview"] or meta["epochs"] != 24 or meta["batch"] != 32
            or meta["mode"] != mode or meta["seed"] != seed or meta["history_sha256"] != sha(history)
            or meta["best_sha256"] != sha(folder / "head.pt")):
        raise ValueError(f"Invalid refiner or training recipe {folder}")
    for file, digest in meta["code"].items():
        if sha(Path(__file__).with_name(file)) != digest:
            raise ValueError("Changed refiner code: " + file)
    rows = [json.loads(s) for s in history.read_text(encoding="utf8").splitlines()]
    if [r["epoch"] for r in rows] != list(range(1, 25)):
        raise ValueError("Missing epochs")
    best = max(rows, key=lambda x: x["dev_iou"])
    if (best["epoch"] != meta["best_epoch"] or abs(best["dev_iou"]-meta["replay"]) > 1e-6
            or meta["steps"] != 24*((meta["train_examples"]+31)//32)):
        raise ValueError("Wrong weight selection or optimizer step count")
    return {"seed": seed, "params": meta["params"], "initial": meta["initial"],
            "train": meta["train"]["patches_sha256"], "dev": meta["valid"]["patches_sha256"],
            "code": meta["code"], "fit": meta["train_script"],
            "order": [(r["step"], r["lr"], r["order_aug_sha256"]) for r in rows]}


def matched(seed: int) -> dict:
    """Accept only interventions with equal data, model initialization and training conditions."""
    keys = [audit_fit(RUN / (p + str(seed)), seed, mode) for mode, p in PREFIX.items()]
    if any(k != keys[0] for k in keys[1:]):
        raise ValueError(f"Unpaired ablations, seed {seed}")
    return keys[0]


def fit_series(seed: int) -> None:
    """Serial GPU fits with matched head initialization and training sample order."""
    for mode in ("rgb", "rival", "shape"):
        name = PREFIX[mode] + str(seed)
        if (RUN / name / "head.json").is_file():
            audit_fit(RUN / name, seed, mode)
            print("Verified previous", name, flush=True)
        else:
            train(mode, name, seed)
        gc.collect()
        torch.cuda.empty_cache()
    write(RUN / f"paired_{seed}.json", matched(seed))
    print("All 3 interventions matched for", seed, flush=True)


def evaluate_series(seed: int) -> None:
    """Run all variants on the full development set, including empty frames and missed vehicles."""
    matched(seed)
    doc = dataset("valid")[1]
    heads = [p + str(seed) for p in PREFIX.values()]
    pending = {}
    for key in heads:
        label = key + "_valid"
        if (RUN / label / "meta.json").is_file():
            cache_rows(RUN / label, "valid", doc)
            meta = read(RUN / label / "meta.json")
            if meta["head_sha256"] != sha(RUN / key / "head.pt") or meta["base_predictions_sha256"] != sha(
                    RUN / "B_valid" / "predictions.jsonl"):
                raise ValueError(f"Changed model or baseline in {key}")
        else:
            pending[key] = label
    if pending:
        refine("valid", "B_valid", pending)
    gc.collect()
    torch.cuda.empty_cache()
    table = {"B": "B_valid", **{p: p + str(seed) + "_valid" for p in PREFIX.values()}}
    dest = "dev_" + str(seed)
    if not (RUN / dest / "results.json").is_file():
        score("valid", table, dest)
    results = read(RUN / dest / "results.json")
    for label, cache in table.items():
        if (results["metadata"][label]["predictions_sha256"] != sha(RUN / cache / "predictions.jsonl")
                or results["models"][label]["all"]["box"] != results["models"]["B"]["all"]["box"]):
            raise ValueError("Inconsistent detector predictions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 73, 101])
    p.add_argument("--stage", choices=("train", "eval", "both"), default="both")
    args = p.parse_args()
    for value in args.seeds:
        if args.stage in ("train", "both"):
            fit_series(value)
        if args.stage in ("eval", "both"):
            evaluate_series(value)
