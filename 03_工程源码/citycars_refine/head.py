# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Learn a signed-distance logit correction while preserving the exact coarse mask at step zero."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

VARIANTS = ("shape", "rgb", "rival")


def inputs(raw: Tensor, mode: str) -> tuple[Tensor, Tensor]:
    """Fixed capacity across arms. Blank excluded planes only, with identical signed-distance skip."""
    if raw.ndim != 4 or raw.shape[1] != 6 or raw.dtype != torch.uint8 or mode not in VARIANTS:
        raise ValueError("Expected uint8 [N,6,H,W] with RGB, mask, distance and rival channels")
    x = raw.float()
    image = (x[:, :3]/255 - .4)/.25
    if mode == "shape":
        image = torch.zeros_like(image)
    # Colour differences supplement absolute intensities under large illumination changes.
    detail = image - F.avg_pool2d(image, kernel_size=7, stride=1, padding=3, count_include_pad=False)
    mask = x[:, 3:4]/127.5 - 1.
    prior = (x[:, 4:5] - 128.)/32.
    rival = x[:, 5:6]/255 if mode == "rival" else torch.zeros_like(mask)
    return torch.cat([image, detail, mask, prior/4., rival], dim=1), prior[:, 0]


def objective(logits: Tensor, truth: Tensor) -> Tensor:
    """Per-instance normalized edge-weighted BCE plus soft Dice. Labels are used only for the loss."""
    logits = logits.float()
    truth = truth.float()
    high = F.max_pool2d(truth[:, None], 5, stride=1, padding=2)
    low = -F.max_pool2d(-truth[:, None], 5, stride=1, padding=2)
    weight = 1. + 2.*(high-low)[:, 0]
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    ce = (bce*weight).sum((1, 2))/weight.sum((1, 2))
    p = logits.sigmoid()
    dice = 1 - (2.*(p*truth).sum((1, 2)) + 1)/((p+truth).sum((1, 2)) + 1)
    return (ce + dice).mean()


def _block(start: int, end: int, stride: int = 1) -> nn.Sequential:
    """Two convolutions with normalization independent of the number of nearby cars."""
    return nn.Sequential(nn.Conv2d(start, end, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(4, end), nn.SiLU(),
                         nn.Conv2d(end, end, 3, padding=1, bias=False), nn.GroupNorm(4, end), nn.SiLU())


def _join(coarse: Tensor, skip: Tensor) -> Tensor:
    """Use the skip grid for exact alignment."""
    return torch.cat([F.interpolate(coarse, size=skip.shape[2:], mode="bilinear", align_corners=False), skip], 1)


class Refinement(nn.Module):
    """Small U-shaped network operating on patches. No output score, box or category branches."""

    def __init__(self) -> None:
        """Initialize an exact identity via zero residuals."""
        super().__init__()
        self.input = _block(9, 16)
        self.stage1 = _block(16, 32, 2)
        self.stage2 = _block(32, 48, 2)
        self.stage3 = _block(48, 64, 2)
        self.up2 = _block(64 + 48, 48)
        self.up1 = _block(48 + 32, 32)
        self.up0 = _block(32 + 16, 16)
        self.last = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Predict logit increments with shape [batch,height,width]."""
        x0 = self.input(x)
        x1 = self.stage1(x0)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        y2 = self.up2(_join(x3, x2))
        y1 = self.up1(_join(y2, x1))
        return self.last(self.up0(_join(y1, x0)))[:, 0].float()
