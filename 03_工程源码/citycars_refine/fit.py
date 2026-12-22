# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Fit B/C/D/E under the same RF-DETR recipe, using only the training and development data."""
import argparse
import datetime as dt
import shutil
import sys
import time
from pathlib import Path

import pytorch_lightning as pl
import torch
from rfdetr.training import RFDETRDataModule, build_trainer

from citycars_lab.boundary import BoundaryCriterion
from citycars_lab.models import WEIGHT_SHA, make_module, model_digest
from citycars_lab.run import Audit, config, data_check

from .plans import LABELS, MAIN, PROJECT, audit_run, fresh, sha, write


def train(arm: str, name: str, epochs: int, seed: int, smoke: bool = False) -> Path:
    """Train without consulting any holdout image. Log actual batch order and strict-best development AP."""
    if arm not in ("B", "C", "D", "E") or epochs < 1 or not 0 <= seed < 2**31:
        raise ValueError("Expected B/C/D/E, positive epochs and a non-negative 31-bit seed")
    if not torch.cuda.is_available():
        raise RuntimeError("RF-DETR training for this experiment requires a CUDA GPU")
    data = PROJECT / "data" / "citycars_smoke" if smoke else MAIN
    data_check(data)
    out = fresh(name)
    tc = config(data, out, epochs, 2, 1e-5, seed)
    pl.seed_everything(seed, workers=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    record = {"command": sys.argv, "started": dt.datetime.now().astimezone().isoformat(),
              "python": sys.executable, "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
              "source_weights_sha256": WEIGHT_SHA, "data_sha256": sha(data / "manifest.json"),
              "annotations": {s: sha(data / s / LABELS) for s in ("train", "valid")},
              "mode": arm, "completed": False, "smoke": smoke}
    for folder in ("citycars_refine", "citycars_lab"):
        dest = out / "scripts" / folder
        dest.mkdir(parents=True)
        for fn in (PROJECT / folder).glob("*.py"):
            shutil.copy2(fn, dest / fn.name)
    summary = out / "run_summary.json"
    write(summary, record)
    try:
        module = make_module(tc, "car")
        if arm in ("C", "D"):
            module.criterion = BoundaryCriterion(module.criterion, "all" if arm == "C" else "near")
        if arm == "E":
            from .sampling import TopUpCriterion
            module.criterion = TopUpCriterion(module.criterion, quota=4, seed=seed)
        record["initial_model_sha256"] = model_digest(module.model)
        write(out / "training_config.json", {"train_config": tc.model_dump(mode="json"),
              "model_config": module.model_config.model_dump(mode="json"),
              "experiment": {"arm": arm, "seed": seed, "quota": 4 if arm == "E" else 0, "smoke": smoke}})
        dm = RFDETRDataModule(module.model_config, tc)
        audit = Audit(out, record["initial_model_sha256"])
        trainer = build_trainer(tc, module.model_config, accelerator="gpu", devices=[0],
                                include_training_callbacks=True, extra_callbacks=[audit],
                                enable_progress_bar=False, enable_model_summary=False)
        trainer.fit(module, datamodule=dm)
        if audit.count != epochs or not (out / "best.pt").is_file():
            raise RuntimeError("Incomplete fit or missing checkpoint")
        if trainer.global_step != epochs * (8 if smoke else 150):
            raise RuntimeError("Unexpected optimizer step count")
        record.update(best_dev_mask_ap=audit.best, steps=trainer.global_step)
        torch.cuda.synchronize()
        record["completed"] = True
    finally:
        record.update(seconds=round(time.monotonic()-start, 2),
                      peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1),
                      peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20, 1))
        write(summary, record)
        print("Saved", summary, "seconds", record["seconds"], flush=True)
    audit_run(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices="BCDE")
    parser.add_argument("name")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="32 training images, 8 dev images")
    train(**vars(parser.parse_args()))
