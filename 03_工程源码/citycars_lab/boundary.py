# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Citycars course extension, December 2026. See README for provenance.
# Matched mask assembly and point sampling adapted from rfdetr/models/criterion.py
# (RF-DETR, LW-DETR, Conditional DETR, DETR, Deformable DETR). Changes:
# independent per-instance disk bands, instance-normalized BCE and point counters.
"""Instance boundaries at transformed target resolution for the Cityscapes ablation."""

from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from rfdetr.models.criterion import SetCriterion, _sample_target_masks_at_points, dice_loss_jit
from rfdetr.models.heads.segmentation import (
    calculate_uncertainty, get_uncertain_point_coords_with_randomness, point_sample,
)


@torch.no_grad()
def bands(masks: Tensor, mode: str, crowd: Tensor | None = None) -> Tensor:
    """Return per-GT booleans, never per-query: repeated queries cannot be neighbours.

    Count covered pixels in Euclidean disks. A radius-2 disk has 13 pixels.
    Outside the canvas is background. Near = ring_i AND union(dilate_j), j != i.
    """
    if mode not in ("all", "near") or masks.ndim != 3:
        raise ValueError("Expected [N,H,W] and mode 'all' or 'near'")
    if not len(masks) or (mode == "near" and len(masks) == 1):
        return torch.zeros_like(masks, dtype=torch.bool)
    active = masks.bool()
    if crowd is not None:
        active = active & ~crowd.bool().reshape(-1, 1, 1)
    axis = torch.arange(-4, 5, device=masks.device)
    d2 = axis[:,None].square() + axis[None,:].square()
    disks = torch.stack((d2 <= 4, d2 <= 16))[:,None].float()
    with torch.autocast(device_type=masks.device.type, enabled=False):
        hits = F.conv2d(active[:,None].float(), disks, padding=4)
    ring = (hits[:,0] > 0.5) & (hits[:,0] < 12.5)
    if mode == "all":
        return ring
    dilated = hits[:,1] > 0.5
    n = dilated.sum(0, dtype=torch.int32)
    return ring & (n > dilated.to(torch.int32))


def weighted_ce(logits: Tensor, labels: Tensor, select: Tensor, count: Tensor, weight: float) -> Tensor:
    """Per-instance weighted mean followed by the original RF-DETR instance denominator."""
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    w = 1.0 + (weight - 1.0) * select.float()
    return ((w * bce).sum(1) / w.sum(1)).sum() / count


class BoundaryCriterion(SetCriterion):
    """Preserve matching, sampling, normalization, auxiliary outputs and Dice."""

    def __init__(self, raw: SetCriterion, mode: str, weight: float = 3.0) -> None:
        """Reuse exactly the attributes of the segmentation criterion constructed by RF-DETR."""
        super().__init__(raw.num_classes, raw.matcher, raw.weight_dict, raw.focal_alpha, raw.losses,
                         raw.group_detr, raw.sum_group_losses, raw.use_varifocal_loss,
                         raw.use_position_supervised_loss, raw.ia_bce_loss, raw.mask_point_sample_ratio,
                         raw.num_keypoints_per_class)
        if mode not in ("all","near") or weight <= 0:
            raise ValueError("Invalid boundary parameters")
        self.mode = mode
        self.weight = weight
        self._cache: list[dict[str, Tensor]] | None = None
        self._hits: Tensor | None = None
        self._points = 0

    def forward(self, outputs: dict[str, Any], targets: list[dict[str, Tensor]],
                num_boxes: Tensor | float | None = None) -> dict[str, Tensor]:
        """Build bands once per image and batch, before matching any decoder layer."""
        self._cache = self._build_bands(targets)
        try:
            return super().forward(outputs, targets, num_boxes=num_boxes)
        finally:
            self._cache = None

    def _build_bands(self, targets: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Use all independent GTs in an image, including those not selected by the matcher."""
        return [{"masks": bands(t["masks"], self.mode, t.get("iscrowd"))} for t in targets]

    def boundary_summary(self) -> dict[str, int | float]:
        """Read and reset training counts, including auxiliary and encoder outputs."""
        hits = int(self._hits.item()) if self._hits is not None else 0
        pts = self._points
        self._points, self._hits = 0, None
        return {"weighted_points": hits, "sampled_points": pts, "weighted_fraction": hits / max(1,pts)}

    def loss_masks(self, outputs: dict[str, Any], targets: list[dict[str, Tensor]],
                   indices: list[tuple[Tensor, Tensor]], num_boxes: Tensor) -> dict[str, Tensor]:
        """Reuse RF-DETR's points and mask labels. Only BCE gets a per-point modifier."""
        if not self.training or not any(len(ids) for ids,_ in indices) or (targets and "valid" in targets[0]):
            return super().loss_masks(outputs, targets, indices, num_boxes)
        pred = outputs["pred_masks"]
        if isinstance(pred, Tensor):
            src = pred[self._get_src_permutation_idx(indices)]
        else:
            # Preserve matcher order and RF-DETR's original dot product on the sparse training path.
            selected = []
            for img, (ids, _) in enumerate(indices):
                if len(ids):
                    q = pred["query_features"][img, ids]
                    s = pred["spatial_features"][img]
                    selected.append(torch.einsum("chw,nc->nhw",s,q) + pred["bias"])
            src = torch.cat(selected, dim=0)
        src = src.unsqueeze(1)
        n = max(src.shape[-2], src.shape[-2]*src.shape[-1] // self.mask_point_sample_ratio)
        with torch.no_grad():
            xy = get_uncertain_point_coords_with_randomness(src, calculate_uncertainty, n, 3, 0.75)
            labels = _sample_target_masks_at_points(targets, indices, xy)
            maps = self._cache if self._cache is not None else self._build_bands(targets)
            selected_points = _sample_target_masks_at_points(maps, indices, xy)
            hits = selected_points.sum(dtype=torch.int64)
            self._hits = hits if self._hits is None else self._hits + hits
            self._points += selected_points.numel()
        logits = point_sample(src, xy, align_corners=False).squeeze(1)
        return {"loss_mask_ce": weighted_ce(logits, labels, selected_points, num_boxes, self.weight),
                "loss_mask_dice": dice_loss_jit(logits, labels, num_boxes)}

