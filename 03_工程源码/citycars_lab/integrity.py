"""Validate inputs, completed runs and checkpoint selection before test evaluation."""
from datetime import datetime
import json
from math import isfinite
from pathlib import Path

from .protocol import DIR, FIT_FILES, LOCK, MODES, sha256, verify_plan

KEY = "val/segm_mAP_50_95"


def read(path: Path) -> dict | list:
    """Read a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_coverage(actual: list[int], expected: list[int]) -> None:
    """Every image exactly once, including those where no cars were predicted."""
    if len(set(actual))!=len(actual) or sorted(actual)!=sorted(expected) or not expected:
        raise ValueError("Missing, repeated, or wrong evaluation images")


def verify_history(rows: list[dict], epochs: int, mode: str) -> dict:
    """Eligibility tests and the preregistered earliest maximum rule."""
    if len(rows)!=epochs or not rows:
        raise ValueError("Incomplete history")
    for i,r in enumerate(rows,start=1):
        if (r["epoch"]!=i or r["step"]!=150*i or not isfinite(r[KEY]) or not r["order_sha256"]
                or r["images_seen"]!=600 or r["images_unique"]!=600):
            raise ValueError(f"Unexpected sample or step count at epoch {i}")
        if mode!="base" and not (0<r["weighted_points"]<=r["sampled_points"]):
            raise ValueError(f"No change to the weighted loss in epoch {i}")
    return max(rows,key=lambda r:r[KEY])


def audit() -> dict:
    """Verify all arms together before any held-out prediction."""
    p = verify_plan()
    started = datetime.fromisoformat(read(LOCK)["created"])
    result = {"protocol_sha256":sha256(LOCK),"arms":{}}
    configs,orders = [],[]
    for arm,mode in MODES.items():
        d = DIR/arm
        summary = read(d/"run_summary.json")
        initial = read(d/"initial.json")
        if (not summary["completed"] or summary["mode"]!=mode or summary["steps"]!=3000
                or initial["step"]!=0 or len(initial["equal_rows"])!=4
                or initial["model_sha256"]!=p["initial_sha256"]
                or summary["initial_model_sha256"]!=p["initial_sha256"]
                or datetime.fromisoformat(summary["started"])<=started
                or summary["data_sha256"]!=p["manifest_sha256"]
                or any(summary["annotations"][s]!=p["gt_sha256"][s] for s in ("train","valid"))):
            raise ValueError(f"Invalid or unfinished fit: {arm}")
        for f in FIT_FILES:
            if sha256(d/"scripts"/f)!=p["source_sha256"][f]:
                raise ValueError(f"Unexpected training source: {arm} {f}")
        cfg = read(d/"training_config.json")
        tc,mc = cfg["train_config"],cfg["model_config"]
        expected = {"epochs":tc["epochs"],"batch":tc["batch_size"],"accumulate":tc["grad_accum_steps"],
                    "lr":tc["lr"],"seed":tc["seed"],"resolution":mc["resolution"],"group_detr":mc["group_detr"],
                    "freeze_encoder":mc["freeze_encoder"],"ema":tc["use_ema"],"test_during_fit":tc["run_test"]}
        if expected!=p["recipe"] or cfg["experiment"]["mode"]!=mode or tc["resume"] is not None:
            raise ValueError(f"Unexpected recipe: {arm}")
        configs.append((mc,{k:v for k,v in tc.items() if k!="output_dir"}))
        hist = [json.loads(r) for r in (d/"history.jsonl").read_text(encoding="utf-8").splitlines()]
        picked = verify_history(hist,tc["epochs"],mode)
        best = read(d/"best.json")
        if (best!={**picked,"sha256":sha256(d/"best.pt")} or summary["best_dev_mask_ap"]!=picked[KEY]):
            raise ValueError(f"Wrong checkpoint: {arm}")
        result["arms"][arm] = {"best_epoch":best["epoch"],"best_sha256":best["sha256"],
            "mask_AP":best[KEY],"train_images_each_epoch":600,"steps":summary["steps"],
            "seconds":summary["seconds"],"peak_MiB":summary["peak_allocated_MiB"]}
        orders.append([r["order_sha256"] for r in hist])
    if not all(c==configs[0] for c in configs):
        raise ValueError("Training configurations differ")
    result["same_epoch_orders"] = [len(set(h))==1 for h in zip(*orders)]
    result["common_model_sha256"] = p["initial_sha256"]
    return result


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))

