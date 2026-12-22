# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Citycars course extension, December 2026. See README for provenance.
"""Train or validate the local RF-DETR car model in an isolated directory."""

import argparse
import datetime as dt
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
from rfdetr.config import SegmentationTrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

from .models import MAIN, MANIFEST_SHA, ROOT, RUNS, WEIGHT_SHA, make_module, model_digest, sha, verify_transfer

from .trace import EpochOrder

KEY = "val/segm_mAP_50_95"


def write_json(path: Path, data: Any) -> None:
    """Publish one complete JSON file at a time."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)


def data_check(root: Path) -> None:
    """Require the recorded split and a single category, without touching test samples."""
    if root == MAIN and sha(root / "manifest.json") != MANIFEST_SHA:
        raise ValueError("Changed main data manifest")
    seen = set()
    for split, sizes in zip(("train", "valid"), ((600, 100), (32, 8))[root != MAIN]):
        data = json.loads((root / split / "_annotations.coco.json").read_text(encoding="utf-8-sig"))
        files = {x["file_name"] for x in data["images"]}
        if len(files) != sizes or len(data["images"]) != sizes or files.intersection(seen):
            raise ValueError("Bad training/development split")
        if [(c["name"], c["id"]) for c in data["categories"]] != [("car", 1)]:
            raise ValueError("Expected car with external category ID 1")
        if not all((root / split / name).is_file() for name in files):
            raise FileNotFoundError(split)
        seen.update(files)


def config(data: Path, out: Path, epochs: int, batch: int, lr: float, seed: int) -> SegmentationTrainConfig:
    """Common recipe for this PC."""
    return SegmentationTrainConfig(
        dataset_dir=str(data), dataset_file="roboflow", output_dir=str(out), class_names=["car"],
        epochs=max(epochs, 1), batch_size=batch, eval_batch_size=1, grad_accum_steps=4 // batch,
        lr=lr, num_workers=0, use_ema=False, multi_scale="off", scale_jitter=False,
        amp_dtype="auto", seed=seed, eval_interval=1, run_test=False, save_dataset_grids=False,
        checkpoint_interval=epochs + 2, tensorboard=False, progress_bar=None, best_model_metric="map",
        compute_val_loss=False, num_sanity_val_steps=0, min_class_support=0, eval_backend="vernier",
    )


def metrics(trainer: pl.Trainer) -> dict[str, float]:
    """Read all validation metrics as fractions."""
    return {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith("val/")}


class Audit(pl.Callback):
    """Verify the true fit model and keep a strict, reloadable best state on disk."""

    def __init__(self, out: Path, initial: str) -> None:
        """Track one run only."""
        self.out, self.initial = out, initial
        self.best = -1.0
        self.started = time.monotonic()
        self.count = 0
        self.order = EpochOrder()

    def on_train_start(self, trainer: pl.Trainer, pl_module: RFDETRModelModule) -> None:
        """Check weights after Lightning setup and before the first update."""
        digest = model_digest(pl_module.model)
        if digest != self.initial or trainer.global_step != 0:
            raise RuntimeError("Training must start from the checked weights at step 0")
        checked = verify_transfer(pl_module)
        write_json(self.out / "initial.json", {"model_sha256": digest, "step": 0, "equal_rows": checked})
        print("Verified car rows and state:", digest, flush=True)

    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: RFDETRModelModule, outputs: Any,
                           batch: Any, batch_idx: int) -> None:
        """Fail early on a nonfinite training loss."""
        self.order.add(batch[1])
        if outputs and not torch.isfinite(outputs["loss"]).all():
            raise FloatingPointError("Nonfinite loss")
        if (batch_idx + 1) % 100 == 0:
            print(f"Epoch {trainer.current_epoch+1}: batch {batch_idx+1}, step {trainer.global_step}", flush=True)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: RFDETRModelModule) -> None:
        """Pick the highest development mask AP and retain the earliest tie."""
        if trainer.sanity_checking:
            return
        vals = metrics(trainer)
        score = vals[KEY]
        if not math.isfinite(score):
            raise FloatingPointError(KEY)
        self.count += 1
        row = dict(epoch=trainer.current_epoch+1, step=trainer.global_step,
                   elapsed_s=round(time.monotonic()-self.started, 2), **vals)
        row.update(self.order.finalize())
        if hasattr(pl_module.criterion, "boundary_summary"):
            row.update(pl_module.criterion.boundary_summary())
            if row["weighted_points"] <= 0:
                raise RuntimeError("Boundary weighting had no effect in this epoch")
        with (self.out / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print("Development:", row, flush=True)
        if score > self.best:
            self.best = score
            tmp = self.out / "best.tmp"
            torch.save(pl_module.model.state_dict(), tmp)
            tmp.replace(self.out / "best.pt")
            write_json(self.out / "best.json", {**row, "sha256": sha(self.out / "best.pt")})


def main() -> None:
    """Only --epochs > 0 fits. All invocations use a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--mode", choices=("base", "all", "near"), default="base")
    parser.add_argument("--reload", type=Path, help="Validate the full best.pt from this runner")
    args = parser.parse_args()
    if args.epochs < 0 or args.lr <= 0 or (args.reload and args.epochs):
        parser.error("Invalid configuration")
    if not args.name.replace("_", "").isalnum():
        parser.error("Use letters, digits and underscores only")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=False)
    data = ROOT / "data" / "citycars_smoke" if args.smoke else MAIN
    data_check(data)
    tc = config(data, out, args.epochs, args.batch, args.lr, args.seed)
    pl.seed_everything(args.seed, workers=True)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    record = {
        "command": sys.argv, "started": dt.datetime.now().astimezone().isoformat(),
        "python": sys.executable, "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
        "source_weights_sha256": WEIGHT_SHA, "data_sha256": sha(data / "manifest.json"),
        "annotations": {s: sha(data / s / "_annotations.coco.json") for s in ("train", "valid")},
        "mode": args.mode, "completed": False,
    }
    source = out / "scripts"
    source.mkdir()
    for fn in Path(__file__).parent.glob("*.py"):
        shutil.copy2(fn, source / fn.name)
    summary = out / "run_summary.json"
    write_json(summary, record)
    try:
        module = make_module(tc, "legacy" if args.reload else "car")
        if args.reload:
            module.model.load_state_dict(torch.load(args.reload, weights_only=True, map_location="cpu"), strict=True)
            record["reload_sha256"] = sha(args.reload)
        if args.mode != "base":
            from .boundary import BoundaryCriterion
            module.criterion = BoundaryCriterion(module.criterion, args.mode)
        record["initial_model_sha256"] = model_digest(module.model)
        write_json(out / "training_config.json", dict(train_config=tc.model_dump(mode="json"),
                   model_config=module.model_config.model_dump(mode="json"), experiment=vars(args)))
        dm = RFDETRDataModule(module.model_config, tc)
        audit = Audit(out, record["initial_model_sha256"])
        trainer = build_trainer(tc, module.model_config, accelerator="gpu", devices=[0],
                                include_training_callbacks=bool(args.epochs),
                                extra_callbacks=[audit] if args.epochs else [],
                                enable_progress_bar=False, enable_model_summary=False)
        if args.epochs:
            trainer.fit(module, datamodule=dm)
            if audit.count != args.epochs or not (out / "best.pt").is_file():
                raise RuntimeError("Evaluation or checkpoint is missing")
            record.update(best_dev_mask_ap=audit.best, steps=trainer.global_step)
        else:
            vals = trainer.validate(module, datamodule=dm, verbose=False)
            result = {k: float(v) for k,v in vals[0].items() if k.startswith("val/")}
            print("Validation only", result)
            if KEY not in result:
                raise RuntimeError("Missing mask metric")
            write_json(out / "val.json", result)
        torch.cuda.synchronize()
        record["completed"] = True
    finally:
        record.update(seconds=round(time.monotonic()-start, 2), peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,1),
                      peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20,1))
        write_json(summary, record)
        print("Saved", summary, "seconds", record["seconds"])


if __name__ == "__main__":
    main()

