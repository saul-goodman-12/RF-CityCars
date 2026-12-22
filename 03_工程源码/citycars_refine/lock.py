# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Select from development measurements, then freeze seeds, assets, comparisons and holdout membership."""
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from .plans import OLD, PROJECT, RUN, audit_run, read, sha

SEEDS = (42, 73, 101)
NAMES_SHA = "4e4b0016c166c77a71d8f5059ab7230eb8ea3236b1e5449c2e9403156d97ab4a"
ABLATIONS = ("Shape", "RGB", "Rival")


def require_membership(ordered: list[str], prior: list[str], expected: str = NAMES_SHA) -> list[str]:
    """Verify Cityscapes val order against the prior 200 and the separate pre-existing 300-name list."""
    if (len(ordered) != 500 or len({v.casefold() for v in ordered}) != 500
            or ordered[:200] != prior or len(prior) != 200):
        raise ValueError("Unexpected first split or duplicate file")
    remaining = ordered[200:]
    if hashlib.sha256("\n".join(remaining).encode()).hexdigest() != expected:
        raise ValueError("Changed holdout order or membership")
    return remaining


def select(summary: list[dict]) -> str:
    """Prefer RGB. Require repeatable additional boundary gains without lower mean mask AP for Rival."""
    if len(summary) != 3 or not all(math.isfinite(v) for row in summary for name in ("B", *ABLATIONS)
                                    for v in row[name]):
        raise ValueError("Need complete results for three paired seeds")

    def beats(a: str, b: str) -> bool:
        """Evaluate the mean and the number of independent head initializations with a positive delta."""
        changes = [r[a][0] - r[b][0] for r in summary]
        return (sum(d > 0 for d in changes) >= 2 and fmean(changes) > 0
                and fmean(r[a][1] - r[b][1] for r in summary) >= 0)

    if beats("Rival", "B") and (not beats("RGB", "B") or beats("Rival", "RGB")):
        return "Rival"
    if beats("RGB", "B"):
        return "RGB"
    raise ValueError("Neither candidate passed the development rule. Stop before holdout access.")


def _files() -> dict:
    """Bind the actual code for preprocessing, model, evaluation, training and decoding to the record."""
    scripts = [PROJECT / "prepare_citycars.py"]
    for folder in (PROJECT / "citycars_lab", PROJECT / "citycars_refine", PROJECT / "src" / "rfdetr"):
        scripts.extend(p for p in folder.rglob("*.py") if not p.name.startswith("test_"))
    return {p.relative_to(PROJECT).as_posix(): sha(p) for p in sorted(scripts)}


def freeze() -> dict:
    """Create the local record exactly once, with the available development evidence."""
    # Imported only on creation to keep read-only CPU verification free of torch and trainer imports.
    from .sweep import matched

    if (RUN / "lock.json").exists():
        return verify()
    observed, source, weights = [], {}, {}
    base = OLD / "B42" if (OLD / "B42").exists() else RUN / "B42"
    audit_run(base)
    weights["B42"] = sha(base / "best.pt")
    heads = {}
    for seed in SEEDS:
        matched(seed)
        result = RUN / ("dev_" + str(seed)) / "results.json"
        r = read(result)
        if r["split"] != "valid" or r["metadata"]["B"]["weights_sha256"] != weights["B42"]:
            raise ValueError("Expected fixed B42 development predictions")
        source[str(seed)] = sha(result)
        stats = r["models"]
        observed.append({k: (stats[k]["adjacent"]["boundary"]["AP"], stats[k]["all"]["mask"]["AP"])
                         for k in ("B", *ABLATIONS)})
        for variant in ABLATIONS:
            name = variant + str(seed)
            file = RUN / name / "head.pt"
            if (stats[variant]["all"]["box"] != stats["B"]["all"]["box"]
                    or r["metadata"][variant]["head_sha256"] != sha(file)
                    or r["metadata"][variant]["weights_sha256"] != weights["B42"]
                    or r["metadata"][variant]["base_predictions_sha256"] != r["metadata"]["B"]["predictions_sha256"]):
                raise ValueError("Inconsistent comparison")
            weights[name] = sha(file)
            heads[name] = name + "_confirm"
    selected = select(observed)
    plan = {"created": dt.datetime.now().astimezone().isoformat(), "seeds": list(SEEDS),
            "selection": "Use RGB unless Rival wins boundary for >=2/3 seeds and on average, "
                         "without lower average mask AP. Require same comparisons against B42.",
            "development": observed, "development_hashes": source, "selected": selected, "primary_seed": SEEDS[0],
            "primary": selected + str(SEEDS[0]) + "-B", "weights": weights, "heads": heads,
            "label_to_cache": {"B": "B_confirm", **heads}, "holdout_filenames_sha256": NAMES_SHA,
            "rule": "Primary adjacent-image Boundary AP delta. Paired image bootstrap 95% lower bound > 0; "
                    "full Mask AP point estimate not lower. Secondary comparisons descriptive.",
            "bootstrap_draws": 1000, "bootstrap_seed": 1218, "code": _files()}
    with (RUN / "lock.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(plan, f, ensure_ascii=False, allow_nan=False, indent=2)
    return verify()


def verify(name: str = "B42") -> dict:
    """Fail on a changed base, head, training source, metric or selection rule."""
    plan = read(RUN / "lock.json")
    if (name != "B42" or plan["code"] != _files() or plan["selected"] != select(plan["development"])
            or plan["holdout_filenames_sha256"] != NAMES_SHA):
        raise ValueError("Changed confirmation plan, method or code")
    base = OLD / "B42" if (OLD / "B42").exists() else RUN / "B42"
    for key, digest in plan["weights"].items():
        path = base / "best.pt" if key == "B42" else RUN / key / "head.pt"
        if digest != sha(path):
            raise ValueError("Changed checkpoint " + key)
    for seed, digest in plan["development_hashes"].items():
        if sha(RUN / f"dev_{seed}" / "results.json") != digest:
            raise ValueError("Changed development evidence")
    return plan


def verify_heads(base: str, mapping: dict[str, str]) -> None:
    """Require all preregistered heads with the same base and output IDs."""
    plan = verify()
    if base != plan["label_to_cache"]["B"] or mapping != plan["heads"]:
        raise ValueError("Unexpected held-out refinement plan")
    if read(RUN / base / "meta.json")["weights_sha256"] != plan["weights"]["B42"]:
        raise ValueError("Changed base predictions")


def verify_score(folders: dict[str, str], draws: int) -> None:
    """Prevent substituted scores, missing seeds or reordering of the primary contrast."""
    plan = verify()
    if list(folders.items()) != list(plan["label_to_cache"].items()) or draws != plan["bootstrap_draws"]:
        raise ValueError("Score plan changed")
    fixed = read(RUN / folders["B"] / "meta.json")
    if fixed["weights_sha256"] != plan["weights"]["B42"]:
        raise ValueError("Wrong reference")
    for key, cache in plan["heads"].items():
        meta = read(RUN / cache / "meta.json")
        if (meta["head_sha256"] != plan["weights"][key] or not meta["fixed_boxes_and_scores"]
                or meta["base_predictions_sha256"] != fixed["predictions_sha256"]):
            raise ValueError("Changed comparison " + key)


if __name__ == "__main__":
    result = freeze()
    print(result["created"], result["primary"], sha(RUN / "lock.json"))
