# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Citycars course extension, December 2026. See README for provenance.
"""Build the single-class Lightning module with the local RF-DETR snapshot."""

import hashlib
from pathlib import Path

import torch
from rfdetr.config import RFDETRSegSmallConfig, SegmentationTrainConfig
from rfdetr.training import RFDETRModelModule

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights" / "rf-detr-seg-small.pt"
MAIN = ROOT / "data" / "citycars_main"
RUNS = ROOT / "runs" / "citycars_1217"
WEIGHT_SHA = "6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3"
MANIFEST_SHA = "9a477e8b1226e36ebbec30e40ead3178ef268a5f7830172605254cde83c260b5"


def sha(path: Path) -> str:
    """Return the SHA-256 of a local file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_module(tc: SegmentationTrainConfig, init: str = "car") -> RFDETRModelModule:
    """Construct the model that is passed to Trainer.fit."""
    if sha(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("Wrong original RF-DETR-Seg Small model")
    if init not in ("car", "legacy", "coco"):
        raise ValueError(f"Unknown initialization: {init}")
    mc = RFDETRSegSmallConfig(num_classes=90 if init == "coco" else 1, pretrain_weights=str(WEIGHTS), group_detr=1,
                              freeze_encoder=True, device="cuda", resolution=384)
    module = RFDETRModelModule(mc, tc, load_encoder_weights=False)
    if init == "car":
        verify_transfer(module, apply=True)
    return module


@torch.no_grad()
def verify_transfer(module: RFDETRModelModule, apply: bool = False) -> list[str]:
    """Copy or check COCO car (index 3) -> dataset car (index 0) for a fresh fit only."""
    src = torch.load(WEIGHTS, weights_only=True, map_location="cpu")["model"]
    state = module.model.state_dict()
    names = ["class_embed"] + [
        f"transformer.enc_out_class_embed.{i}" for i in range(len(module.model.transformer.enc_out_class_embed))
    ]
    checked = []
    for name in names:
        for field in ("weight", "bias"):
            key = name + "." + field
            target = state[key]
            if target.shape[0] != 2 or src[key].shape[0] != 91:
                raise ValueError("Not a COCO-to-one-class transfer: " + key)
            if apply:
                target[0].copy_(src[key][3])
            if not torch.equal(target[0].cpu(), src[key][3]) or not torch.equal(target[1].cpu(), src[key][1]):
                raise RuntimeError("The exact parameter check failed: " + key)
            checked.append(key)
    return checked


def model_digest(net: torch.nn.Module) -> str:
    """Compute a portable, order-independent model state hash for the run log."""
    digest = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        digest.update(f"{name}|{value.dtype}|{list(value.shape)}".encode())
        digest.update(value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

