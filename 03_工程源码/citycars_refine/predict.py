# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Run unchanged RF-DETR postprocessing. Keep all top-100 candidates classified as car."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytorch_lightning as pl
import torch
from PIL import Image
from rfdetr.datasets.coco import make_coco_transforms_square_div_64
from rfdetr.training import RFDETRDataModule
from rfdetr.utilities.tensors import NestedTensor

from citycars_lab.models import make_module, model_digest
from citycars_lab.predict import serialize
from citycars_lab.run import config
from .data import cache_rows, dataset
from .plans import MAIN, OLD, RUN, audit_run, fresh, read, sha, write


def model_path(name: str) -> Path:
    """Use an audited old fit if present, else a locally reproduced fit."""
    if not name.replace("_", "").isalnum():
        raise ValueError("Invalid model name")
    return OLD / name if (OLD / name).exists() else RUN / name


class Detector:
    """A fixed segmentation checkpoint with no annotation argument for inference."""

    def __init__(self, name: str) -> None:
        """Require exact best.pt and the same preprocessing for all interventions."""
        self.folder = model_path(name)
        history = audit_run(self.folder)
        if history["model"]["resolution"] != 384 or history["model"]["num_classes"] != 1:
            raise ValueError("Expected a one-class 384px model")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("This inference protocol requires CUDA bf16")
        self.digest = read(self.folder / "best.json")["sha256"]
        self.device = torch.device("cuda")
        pl.seed_everything(42, workers=True)
        torch.set_float32_matmul_precision("high")
        tc = config(MAIN, RUN, 20, 2, 1e-5, 42)
        self.module = make_module(tc, "legacy")
        self.module.model.load_state_dict(torch.load(self.folder / "best.pt", map_location="cpu",
                                                     weights_only=True), strict=True)
        self.model_sha = model_digest(self.module.model)
        self.module.eval().to(self.device)
        self.transform = make_coco_transforms_square_div_64("val", 384, scale_jitter=False)

    def tensor(self, rgb: Image.Image) -> torch.Tensor:
        """Execute the upstream validation transform on the image alone."""
        return self.transform(rgb, None)[0][None]

    @torch.inference_mode()
    def raw(self, rgb: Image.Image) -> dict:
        """Return native masks, labels, boxes and scores, without disk serialization."""
        x = self.tensor(rgb).to(self.device)
        padding = torch.zeros((1, *x.shape[2:]), dtype=torch.bool, device=self.device)
        size = torch.tensor([[rgb.height, rgb.width]], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.module.postprocess(self.module.model(NestedTensor(x, padding)), size)[0]

    @torch.inference_mode()
    def check_equivalence(self, folder: Path, doc: dict, count: int = 3) -> int:
        """Compare the image-only path to the annotated RF-DETR loader on development data only."""
        if folder != MAIN / "valid":
            raise ValueError("Use valid for equivalence checks")
        dm = RFDETRDataModule(self.module.model_config, self.module.train_config)
        dm.setup("validate")
        loader = iter(dm.val_dataloader())
        for i in range(count):
            batch = dm.transfer_batch_to_device(next(loader), self.device, 0)
            im = doc["images"][i]
            with Image.open(folder / im["file_name"]) as source:
                rgb = source.convert("RGB")
            if int(batch[1][0]["image_id"].item()) != im["id"] or not torch.equal(
                    self.tensor(rgb), batch[0].tensors.cpu()):
                raise ValueError("Validation preprocessing changed")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                baseline = self.module.predict_step(batch, i)[0]
            observed = self.raw(rgb)
            for key in ("masks", "labels", "scores", "boxes"):
                if not torch.equal(baseline[key], observed[key]):
                    raise ValueError(f"Different {key} at {im['id']}")
            del baseline, observed, batch
        return count


def generate(name: str, split: str, dest: str, check: bool = False, limit: int = 0) -> dict:
    """Materialize one verified cache, measuring timings after a short warmup."""
    if limit < 0 or (limit and split != "valid"):
        raise ValueError("Partial runs allowed only on valid")
    if split == "confirm":
        from .lock import verify
        verify(name)
    folder, doc = dataset(split)
    out = fresh(dest)
    detector = Detector(name)
    verified = detector.check_equivalence(folder, doc) if check else 0
    frames = doc["images"][:limit or None]
    tmp = out / "predictions.partial"
    n = 0
    sizes, seconds = [], []
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with tmp.open("x", encoding="utf8", newline="\n") as stream:
        for index, im in enumerate(frames, 1):
            with Image.open(folder / im["file_name"]) as source:
                rgb = source.convert("RGB")
            if rgb.size != (im["width"], im["height"]):
                raise ValueError("Unexpected image size")
            torch.cuda.synchronize()
            tick = time.perf_counter()
            raw = detector.raw(rgb)
            torch.cuda.synchronize()
            seconds.append(time.perf_counter() - tick)
            predictions = serialize(raw, im["id"], 0, (rgb.height, rgb.width))
            del raw
            sizes.append(len(predictions))
            n += sizes[-1]
            row = {"image_id": im["id"], "predictions": predictions}
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            if index % 25 == 0 or index == len(frames):
                print(f"{dest} {index}/{len(frames)}, {n} candidates, {time.perf_counter()-start:.1f}s", flush=True)
    final = out / "predictions.jsonl"
    tmp.replace(final)
    ms = 1000*np.asarray(seconds[5:] or seconds)
    meta = {"model": name, "model_sha256": detector.model_sha, "weights_sha256": detector.digest,
            "predictions_sha256": sha(final), "frames": len(frames), "split": split, "preview": bool(limit),
            "count": n, "forward_equivalence": verified, "seconds": time.perf_counter()-start,
            "median_model_ms": float(np.median(ms)), "p95_model_ms": float(np.percentile(ms, 95)),
            "peak_allocated_MiB": torch.cuda.max_memory_allocated()/2**20,
            "timing": "Batch 1, PIL RGB to native postprocessed CUDA tensors. Excludes decode and serialization.",
            "source": sha(Path(__file__)), "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    write(out / "meta.json", meta)
    cache_rows(out, split, {**doc, "images": frames})
    print(meta, flush=True)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("split", choices=["train", "valid", "confirm"])
    p.add_argument("dest")
    p.add_argument("--check", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    cv2.setNumThreads(1)
    generate(**vars(p.parse_args()))
