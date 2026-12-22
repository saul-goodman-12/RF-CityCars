# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""PyCharm entry point. Run without arguments to show a car segmentation example from the locked experiment."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RUN = PROJECT / "runs" / "citycars_1218"


def execute(*args: str) -> None:
    """Run only the selected project Python, with offline and bounded CPU settings scoped to this invocation."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(PROJECT), str(PROJECT / "src"))),
           "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "NO_ALBUMENTATIONS_UPDATE": "1",
           "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4",
           "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"}
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, "-B", "-u", *args], cwd=PROJECT, env=env, check=True)


def command(module: str, *args: str) -> None:
    """Start a fresh interpreter so GPU memory is released at every stage."""
    execute("-m", "citycars_refine." + module, *args)


def prepare(archives: Path) -> None:
    """On a clean copy, run the original conversion and reproduce the frozen baseline once."""
    if not (PROJECT / "weights" / "rf-detr-seg-small.pt").is_file():
        raise FileNotFoundError("Place the official checkpoint at weights/rf-detr-seg-small.pt first.")
    data = PROJECT / "data" / "citycars_main"
    if not data.exists():
        execute("prepare_citycars.py", "--images", str(archives / "leftImg8bit_trainvaltest.zip"),
                "--labels", str(archives / "gtFine_trainvaltest.zip"), "--out", str(data),
                "--preset", "main", "--seed", "42")
    if not (PROJECT / "runs" / "citycars_1217" / "B42").exists() and not (RUN / "B42").exists():
        command("fit", "B", "B42", "--epochs", "20", "--seed", "42")
    command("pilot", "base")
    for split, path in (("train", "train_rois"), ("valid", "dev_rois")):
        if not (RUN / path / "meta.json").exists():
            command("patches", split, "--dest", path)


def pilot() -> None:
    """D/E three-epoch diagnosis, separate from the main refinement study."""
    for key in ("D", "E"):
        if not (RUN / (key + "_pilot") / "run_summary.json").exists():
            command("fit", key, key + "_pilot", "--epochs", "3")
    command("pilot", "pilot")
    if not (RUN / "pilot_eval" / "results.json").exists():
        command("score", "valid", "pilot_eval", "D=D_valid", "E=E_valid", "--draws", "500")


def main() -> None:
    """Default to inference. No automatic fitting when opening a file in the IDE."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", nargs="?", choices=("check", "demo", "prepare", "pilot", "train", "confirm",
                                               "verify", "benchmark", "all"), default="demo")
    p.add_argument("--archives", type=Path, help="Folder containing the two official ZIPs")
    p.add_argument("--image", type=Path, help="Custom input for demo mode")
    args = p.parse_args()
    if args.stage in ("prepare", "all", "confirm") and args.archives is None:
        p.error("Provide --archives with the original ZIP folder.")
    archives = args.archives.resolve() if args.archives else None
    if args.stage in ("check", "all"):
        for package in ("citycars_lab", "citycars_refine"):
            execute("-m", "unittest", "discover", "-s", package, "-t", ".")
    if args.stage in ("prepare", "all"):
        prepare(archives)
    if args.stage in ("pilot", "all"):
        pilot()
    if args.stage in ("train", "all"):
        command("sweep")
    if args.stage in ("confirm", "all"):
        command("confirm", str(archives))
    if args.stage in ("verify", "confirm", "all"):
        command("verify_results")
    if args.stage in ("benchmark", "all") and not (RUN / "timing" / "result.json").is_file():
        command("benchmark", "timing")
    if args.stage in ("demo", "all"):
        options = ["--image", str(args.image.resolve())] if args.image else []
        command("demo", *options)


if __name__ == "__main__":
    main()
