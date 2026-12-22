# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Execute the locked split once, restarting complete verified stages without changing comparisons."""
import argparse
import subprocess
import sys
from pathlib import Path

from .data import cache_rows, dataset
from .holdout import convert
from .lock import freeze, verify_score
from .plans import PROJECT, RUN, read, sha


def _run(*args: str) -> None:
    """Use an isolated child process so CPU evaluation can reuse GPU/host memory."""
    subprocess.run([sys.executable, "-B", "-u", "-m", *args], cwd=PROJECT, check=True)


def confirm(archives: Path) -> dict:
    """No training, checkpoint search or recipe editing is performed on the final images."""
    plan = freeze()
    print("Frozen", plan["created"], plan["primary"], sha(RUN / "lock.json"), flush=True)
    data = convert(archives)
    print("No reused PNGs", data["frames"], "frames", data["cars"], "independent cars", flush=True)
    split = "confirm"
    _, doc = dataset(split)
    base = plan["label_to_cache"]["B"]
    if not (RUN / base / "meta.json").is_file():
        _run("citycars_refine.predict", "B42", split, base)
    cache_rows(RUN / base, split, doc)
    if not all((RUN / d / "meta.json").is_file() for d in plan["heads"].values()):
        _run("citycars_refine.apply", split, base, *(f"{k}={v}" for k, v in plan["heads"].items()))
    folders = plan["label_to_cache"]
    draws = plan["bootstrap_draws"]
    verify_score(folders, draws)
    if not (RUN / "final" / "results.json").is_file():
        _run("citycars_refine.score", split, "final", *(f"{k}={v}" for k, v in folders.items()),
             "--draws", str(draws))
    report = read(RUN / "final" / "results.json")
    if report["folders"] != folders or report["split"] != split or report["draws"] != draws:
        raise ValueError("Invalid final record")
    for key, directory in folders.items():
        if report["metadata"][key]["predictions_sha256"] != sha(RUN / directory / "predictions.jsonl"):
            raise ValueError("Changed prediction file " + key)
        if report["models"][key]["all"]["box"] != report["models"]["B"]["all"]["box"]:
            raise ValueError("Inconsistent fixed detection scores")
    for metric, table in report["intervals"].items():
        print(plan["primary"], metric, table[plan["primary"]], flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    confirm(p.parse_args().archives)
