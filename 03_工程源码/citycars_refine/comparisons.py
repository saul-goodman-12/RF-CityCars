# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Paired image resampling and vehicle-pair diagnostics. Values are fractions, not AP points."""
from itertools import combinations

import numpy as np

from citycars_lab.metrics import ap_from_images


def _contrast(value: float, diff: np.ndarray) -> dict:
    """Construct a percentile interval for one paired difference."""
    if diff.size == 0 or not np.isfinite(diff).all():
        raise ArithmeticError("Invalid resamples")
    return {"estimate": float(value), "interval": np.percentile(diff, [2.5, 97.5]).tolist(),
            "draws": len(diff)}


def pair_summary(records: list[dict], ref: str, candidate: str, draws: int = 1000) -> dict:
    """Resample scenes with all pairs. Report missed pairs and conditional local errors together."""
    if not records or ref == candidate or draws < 1:
        raise ValueError("Need distinct arms, nonempty pairs and positive draws")
    ids, ix = np.unique([r["image_id"] for r in records], return_inverse=True)
    models = [ref, candidate]
    counts = np.array([[r["arms"][k]["count"] for r in records] for k in models])
    found = counts == 2
    common = found.all(0)
    rng = np.random.default_rng(1218)
    sample = rng.integers(len(ids), size=(draws, len(ids)))

    def resample(weights: np.ndarray) -> np.ndarray:
        return np.bincount(ix, weights=weights, minlength=len(ids))[sample].sum(1)

    n = resample(np.ones(len(ix)))
    change = found[1].astype(float) - found[0]
    summary = {"images": len(ids), "pairs": len(records), "common": int(common.sum()),
               "common_images": len(np.unique(ix[common])), "models": {},
               "recall": _contrast(change.mean(), resample(change)/n), "error": None}
    for j, name in enumerate(models):
        summary["models"][name] = {"both": int(found[j].sum()), "one": int((counts[j] == 1).sum()),
                                   "neither": int((counts[j] == 0).sum()),
                                   "recall": float(found[j].mean()), "common_error": None}
    if common.any():
        errors = np.array([[r["arms"][k]["error"] if use else 0. for r, use in zip(records, common)]
                           for k in models], dtype=float)
        for j, name in enumerate(models):
            summary["models"][name]["common_error"] = float(errors[j, common].mean())
        n_common = resample(common)
        ok = n_common > 0
        diff = errors[1] - errors[0]
        if ok.any():
            summary["error"] = _contrast(diff[common].mean(), resample(diff)[ok]/n_common[ok])
    return summary


def paired_ap(arms: dict, ids: list[int], draws: int = 1000) -> dict:
    """Resample actual image records including score ties, empty frames and duplicate draws."""
    if len(arms) < 2 or not ids or len(set(ids)) != len(ids) or draws < 1:
        raise ValueError("Expected distinct arms, unique IDs and positive draws")
    ids = sorted(ids)
    support = np.array([[records[i]["n"] for i in ids] for records in arms.values()])
    if not np.array_equal(support.min(0), support.max(0)) or not support[0].sum():
        raise ValueError("Unmatched or empty populations")
    rng = np.random.default_rng(1218)
    sample = rng.integers(len(ids), size=(draws, len(ids)))
    missing = support[0][sample].sum(1) == 0
    while missing.any():
        sample[missing] = rng.integers(len(ids), size=(int(missing.sum()), len(ids)))
        missing = support[0][sample].sum(1) == 0
    idx = sample.tolist()
    actual, sims = {}, {}
    for name, blocks in arms.items():
        table = [blocks[i] for i in ids]
        actual[name] = ap_from_images(table)
        sims[name] = np.asarray([ap_from_images([table[i] for i in s]) for s in idx])
    return {f"{b}-{a}": _contrast(actual[b] - actual[a], sims[b] - sims[a])
            for a, b in combinations(arms, 2)}
