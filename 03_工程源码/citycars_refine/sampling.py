# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Budgeted supervision of facing car edges for RF-DETR.

Mask assembly and original point sampling follow citycars_lab.boundary and
RF-DETR SetCriterion. Pixel identifiers, quota and replacements are new.
"""
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from rfdetr.models.criterion import SetCriterion, _sample_target_masks_at_points, dice_loss_jit
from rfdetr.models.heads.segmentation import (
    calculate_uncertainty, get_uncertain_point_coords_with_randomness, point_sample,
)

from citycars_lab.boundary import BoundaryCriterion, weighted_ce


@torch.no_grad()
def _bank(band: Tensor, quota: int, rng: torch.Generator) -> Tensor:
    """Sample up to q distinct band pixels per GT once per batch, plus-one IDs, zero means padding."""
    if band.ndim != 3 or quota < 1:
        raise ValueError("Expected [N,H,W] and a positive quota")
    support = band.flatten(1)
    rank = torch.rand(support.shape, device=band.device, generator=rng)
    values, ids = rank.masked_fill_(~support, -1).topk(min(quota, support.shape[1]), dim=1)
    return torch.where(values >= 0, ids + 1, 0)


@torch.no_grad()
def _fill(xy: Tensor, band: Tensor, bank: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Replace only non-hits of the random tail. Count distinct existing hits by pixel identity."""
    rows, count, _ = xy.shape
    h, w = band.shape[-2:]
    if h*w >= 2**24:
        raise ValueError("Pixel IDs must be exactly representable in float32")
    # Use the same align_corners=False nearest rule, even on exact ties.
    ids = torch.arange(1, h*w+1, dtype=torch.float32, device=xy.device).reshape(1, h, w)
    seen = point_sample((ids * band)[:, None], xy, mode="nearest", align_corners=False).squeeze(1).long()
    ordered = seen.sort(dim=1).values
    distinct = ((ordered > 0) & (ordered != F.pad(ordered[:, :-1], (1, 0)))).sum(1)
    # A bank of q distinct entries always supplies q-s missing ones if s were already observed.
    used = (bank[:, :, None] == seen[:, None, :]).any(-1)
    available = bank.masked_fill(used, 0)
    start = int(.75 * count)
    k = min(count - start, bank.shape[1])
    candidates = available.topk(k, dim=1).values
    priority = torch.arange(start, count, device=xy.device).expand(rows, -1)
    free, slot = priority.masked_fill(seen[:, start:] != 0, -1).topk(k, dim=1)
    slot = slot + start
    valid = (free >= 0) & (candidates > 0)
    valid &= distinct[:, None] + torch.arange(k, device=xy.device) < bank.shape[1]
    pixel = (candidates - 1).clamp_min(0)
    centers = torch.stack(((pixel % w + .5)/w, (pixel // w + .5)/h), dim=-1)
    slot_xy = slot[:, :, None].expand(-1, -1, 2)
    update = torch.where(valid[:, :, None], centers, xy.gather(1, slot_xy))
    changed = torch.zeros_like(seen, dtype=torch.bool).scatter_(1, slot, valid)
    return xy.scatter(1, slot_xy, update), seen > 0, changed


@torch.no_grad()
def replenish(xy: Tensor, near: Tensor, quota: int = 4, seed: int = 42) -> Tensor:
    """Convenience entry point for aligned, independent instances."""
    if (quota < 0 or xy.ndim != 3 or xy.shape[2] != 2 or near.ndim != 3 or xy.shape[0] != near.shape[0]
            or near.dtype != torch.bool or near.device != xy.device):
        raise ValueError("Expected points [N,P,2], boolean bands [N,H,W], non-negative quota")
    if not quota or not xy.numel():
        return xy
    rng = torch.Generator(device=xy.device).manual_seed(seed)
    return _fill(xy, near, _bank(near, quota, rng))[0]


class TopUpCriterion(BoundaryCriterion):
    """Keep the original Dice coordinates, replacing at most q random BCE points per match."""

    def __init__(self, raw: SetCriterion, quota: int = 4, seed: int = 42) -> None:
        """Use a private generator so upstream randomness remains paired with D."""
        if quota < 0:
            raise ValueError("Quota must be non-negative")
        super().__init__(raw, "near", 3.)
        self.quota = quota
        self.seed = seed
        self._rng: torch.Generator | None = None
        self._totals: Tensor | None = None

    def _build_bands(self, targets: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Generate candidate pixel IDs in GT order, reused by all decoder layers."""
        entries = super()._build_bands(targets)
        if self.training and self.quota:
            for entry in entries:
                mask = entry["masks"]
                if self._rng is None or self._rng.device != mask.device:
                    self._rng = torch.Generator(device=mask.device).manual_seed(self.seed + 1218)
                entry["bank"] = _bank(mask, self.quota, self._rng)
        return entries

    def boundary_summary(self) -> dict[str, float | int]:
        """Reset observed coverage, counting matched training rows across losses, not unique cars."""
        data = super().boundary_summary()
        counters = [0]*4 if self._totals is None else self._totals.tolist()
        self._totals = None
        data.update(zip(("eligible", "zero_before", "zero_after", "extra"), counters))
        return data

    def loss_masks(self, outputs: dict[str, Any], targets: list[dict[str, Tensor]],
                   indices: list[tuple[Tensor, Tensor]], num_boxes: Tensor) -> dict[str, Tensor]:
        """The quota-off control delegates to D. E only changes the BCE samples."""
        if (not self.quota or not self.training or not any(len(ids) for ids, _ in indices)
                or (targets and "valid" in targets[0])):
            return super().loss_masks(outputs, targets, indices, num_boxes)
        pred = outputs["pred_masks"]
        if isinstance(pred, Tensor):
            src = pred[self._get_src_permutation_idx(indices)]
        else:
            layers = []
            for i, (ids, _) in enumerate(indices):
                if len(ids):
                    q = pred["query_features"][i, ids]
                    layers.append(torch.einsum("chw,nc->nhw", pred["spatial_features"][i], q) + pred["bias"])
            src = torch.cat(layers, dim=0)
        src = src.unsqueeze(1)
        n = max(src.shape[-2], src.shape[-2] * src.shape[-1] // self.mask_point_sample_ratio)
        with torch.no_grad():
            xy = get_uncertain_point_coords_with_randomness(src, calculate_uncertainty, n, 3, .75)
            dice_labels = _sample_target_masks_at_points(targets, indices, xy)
            entries = self._cache if self._cache is not None else self._build_bands(targets)
            matched = [(entry, idx) for entry, (_, idx) in zip(entries, indices) if len(idx)]
            band = torch.cat([entry["masks"][idx] for entry, idx in matched])
            bank = torch.cat([entry["bank"][idx] for entry, idx in matched])
            new_xy, original, changed = _fill(xy, band, bank)
            hit = original | changed
            labels = _sample_target_masks_at_points(targets, indices, new_xy)
            eligible = (bank > 0).any(1)
            totals = torch.stack((eligible.sum(), (eligible & ~original.any(1)).sum(),
                                  (eligible & ~hit.any(1)).sum(), changed.sum()))
            self._totals = totals if self._totals is None else self._totals + totals
            hits = hit.sum()
            self._hits = hits if self._hits is None else self._hits + hits
            self._points += hit.numel()
        logits = point_sample(src, xy, align_corners=False).squeeze(1)
        bce_logits = torch.where(changed, point_sample(src, new_xy, align_corners=False).squeeze(1), logits)
        return {"loss_mask_ce": weighted_ce(bce_logits, labels, hit, num_boxes, self.weight),
                "loss_mask_dice": dice_loss_jit(logits, dice_labels, num_boxes)}
