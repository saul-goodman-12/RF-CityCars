# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Fit small patch refiners from cached B42 detections. Checkpoint selection never uses the holdout."""
import argparse
import datetime as dt
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .head import VARIANTS, Refinement, inputs, objective
from .patches import load
from .plans import RUN, fresh, read, sha, write

SELECTION = "Max mean mask IoU on matched development patches, earliest tie. Not full-image AP."


def state_hash(net: torch.nn.Module) -> str:
    """Fingerprint initialization independently of torch.save archive metadata."""
    h = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        h.update(name.encode("utf8"))
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_head(path: Path, device: torch.device) -> tuple[Refinement, dict]:
    """Insist on the recorded best state and a compatible implementation."""
    meta = read(path / "head.json")
    if (not meta["completed"] or meta["best_sha256"] != sha(path / "head.pt")
            or any(sha(Path(__file__).with_name(k)) != v for k, v in meta["code"].items())):
        raise ValueError(f"Unverified refiner {path}")
    net = Refinement()
    net.load_state_dict(torch.load(path / "head.pt", weights_only=True, map_location="cpu"), strict=True)
    return net.eval().to(device, memory_format=torch.channels_last), meta


@torch.inference_mode()
def proxy(net: Refinement, data: Tensor, mode: str, batch: int) -> tuple[float, float]:
    """Mean end-of-epoch overlap on paired patches for selection only, at the 128px grid."""
    net.eval()
    scores = []
    for rows in data.split(batch):
        x, prior = inputs(rows[:, :6], mode)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            residual = net(x.contiguous(memory_format=torch.channels_last))
        gt = rows[:, 6].bool()
        candidates = torch.stack([prior > 0, prior + residual > 0])
        den = (candidates | gt).sum((2, 3)).clamp_min(1)
        scores.append((candidates & gt).sum((2, 3)) / den)
    return tuple(torch.cat(scores, 1).double().mean(1).tolist())


def train(mode: str, name: str, seed: int = 42, epochs: int = 24, batch: int = 32, limit: int = 0) -> dict:
    """Hold initialization, permutation, augmentation, capacity and optimizer fixed across feature variants."""
    if mode not in VARIANTS or min(batch, epochs) < 1 or limit < 0 or seed < 0:
        raise ValueError("Invalid fit parameters")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The training recipe expects a CUDA device supporting bfloat16")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    train_set, tr = load(RUN / "train_rois", "train")
    dev_set, va = load(RUN / "dev_rois", "valid")
    if tr["weights_sha256"] != va["weights_sha256"] or tr["patches_sha256"] == va["patches_sha256"]:
        raise ValueError("Inconsistent train / development provenance")
    dest = fresh(name)
    train_data = torch.as_tensor(np.array(train_set[:limit or None]), device=device).permute(0, 3, 1, 2)
    dev_data = torch.as_tensor(np.array(dev_set[:limit or None]), device=device).permute(0, 3, 1, 2)
    net = Refinement().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=.00005)
    code = {k: sha(Path(__file__).with_name(k)) for k in ("head.py", "roi.py", "patches.py")}
    meta = {"mode": mode, "seed": seed, "epochs": epochs, "batch": batch, "train_examples": len(train_data),
            "dev_examples": len(dev_data), "preview": bool(limit), "selection": SELECTION,
            "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "initial": state_hash(net),
            "params": sum(p.numel() for p in net.parameters()), "train": tr, "valid": va, "code": code,
            "train_script": sha(Path(__file__)), "completed": False, "started": dt.datetime.now().astimezone().isoformat()}
    write(dest / "head.json", meta)
    print(name, "parameters", meta["params"], "examples", len(train_data), len(dev_data), flush=True)
    best = -1.
    n = len(train_data)
    step = 0
    with (dest / "history.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for epoch in range(1, epochs+1):
            net.train()
            lr = opt.param_groups[0]["lr"]
            order = rng.permutation(n)
            flip = rng.random(n) < .5
            trace = hashlib.sha256(order.tobytes() + flip.tobytes()).hexdigest()
            ids = torch.from_numpy(order).to(device)
            flips = torch.from_numpy(flip).to(device)
            train_loss = torch.zeros((), device=device)
            for j in range(0, n, batch):
                block = train_data.index_select(0, ids[j:j+batch])
                # Flip all predicted planes and the supervision mask together.
                block = torch.where(flips[j:j+batch, None, None, None], block.flip(-1), block)
                x, prior = inputs(block[:, :6], mode)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    residual = net(x.contiguous(memory_format=torch.channels_last))
                loss = objective(residual + prior, block[:, 6])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                opt.step()
                train_loss += loss.detach()*len(block)
                step += 1
            sched.step()
            original, value = proxy(net, dev_data, mode, batch)
            row = {"epoch": epoch, "step": step, "lr": lr, "loss": float(train_loss/n),
                   "coarse_iou": original, "dev_iou": value, "order_aug_sha256": trace,
                   "elapsed_s": round(time.perf_counter()-start, 3)}
            if not math.isfinite(row["loss"]) or not math.isfinite(value):
                raise FloatingPointError("Nonfinite epoch")
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if value > best:
                best = value
                tmp = dest / "weights.tmp"
                torch.save(net.state_dict(), tmp)
                tmp.replace(dest / "head.pt")
                meta.update(best_epoch=epoch, best_dev_iou=value, best_sha256=sha(dest / "head.pt"))
            print(f"{name} epoch {epoch:2}/{epochs} loss={row['loss']:.5f}, ROI IoU {original:.5f} -> {value:.5f}, "
                  f"elapsed={row['elapsed_s']}s", flush=True)
    net.load_state_dict(torch.load(dest / "head.pt", map_location="cpu", weights_only=True), strict=True)
    _, replay = proxy(net, dev_data, mode, batch)
    if abs(replay-best) > 1e-6:
        raise ValueError("Selected checkpoint did not reproduce development proxy")
    meta.update(completed=True, steps=step, replay=replay, seconds=round(time.perf_counter()-start, 3),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20, history_sha256=sha(dest / "history.jsonl"))
    write(dest / "head.json", meta)
    print("Verified selected state", name, meta["best_epoch"], replay, meta["seconds"], flush=True)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=VARIANTS)
    p.add_argument("name")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="Smoke test only. Ineligible for confirmation.")
    train(**vars(p.parse_args()))
