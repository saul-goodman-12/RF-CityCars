# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Check the matched short experiment, reload best weights, and prepare development predictions."""
import argparse
import gc

import cv2
import torch

from .data import cache_rows, dataset
from .plans import RUN, compare_runs, read, sha, write
from .predict import generate, model_path


def run_queue(task: str) -> None:
    """Reuse only intact, matched caches. Omit previously completed sources on restart."""
    cv2.setNumThreads(1)
    if task in ("all", "pilot"):
        pair = compare_runs(RUN / "D_pilot", RUN / "E_pilot")
        print(pair)
        write(RUN / "pilot_check.json", pair)
    tasks = []
    if task in ("all", "base"):
        tasks += [("B42", "valid", "B_valid", True)]
    if task in ("all", "pilot"):
        tasks += [(key + "_pilot", "valid", key + "_valid", False) for key in ("D", "E")]
    if task in ("all", "base"):
        tasks += [("B42", "train", "B_train", False)]
    for name, split, dest, check in tasks:
        out = RUN / dest
        if (out / "meta.json").is_file():
            record = read(out / "meta.json")
            if (record["weights_sha256"] != sha(model_path(name) / "best.pt")
                    or record["model"] != name or (check and not record["forward_equivalence"])):
                raise ValueError(f"Stale {dest}")
            cache_rows(out, split, dataset(split)[1])
            print("Verified", dest, flush=True)
        else:
            generate(name, split, dest, check=check)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("pilot", "base", "all"))
    run_queue(p.parse_args().task)
