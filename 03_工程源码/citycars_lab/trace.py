"""Audit training image order without affecting random number generators."""
import hashlib
import json

import torch


class EpochOrder:
    """One small integer per training image. CPU transfer once per epoch."""

    def __init__(self) -> None:
        self.ids: list[torch.Tensor] = []

    def add(self, targets: list[dict]) -> None:
        """Record the actual batch, including repeats."""
        self.ids.extend(torch.as_tensor(t["image_id"]).detach().reshape(-1) for t in targets)

    def finalize(self) -> dict[str, int | str]:
        """Hash ids in observation order. Never record image contents."""
        ids = torch.cat(self.ids).cpu().tolist() if self.ids else []
        self.ids.clear()
        digest = hashlib.sha256(json.dumps(ids,separators=(",",":")).encode("ascii")).hexdigest()
        return {"images_seen": len(ids), "images_unique": len(set(ids)), "order_sha256": digest}

