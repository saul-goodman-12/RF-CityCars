"""Lock adjacency subsets from Cityscapes annotations only. No predictions required."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mu

from .geometry import grid384, pairs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "citycars_main"
RUNS = ROOT / "runs" / "citycars_1217"


def annotations(split: str) -> tuple[dict, dict[int, list[dict]]]:
    """Load original-size annotations and group them by image id."""
    doc = json.loads((DATA / split / "_annotations.coco.json").read_text(encoding="utf-8-sig"))
    by_id = defaultdict(list)
    for ann in doc["annotations"]:
        if ann["category_id"] != 1:
            raise ValueError("Unexpected class")
        by_id[ann["image_id"]].append(ann)
    return doc, by_id


def decode(ann: dict) -> np.ndarray:
    """Decode native-size compressed or uncompressed COCO RLE."""
    rle = ann["segmentation"]
    if isinstance(rle["counts"], list):
        rle = mu.frPyObjects(rle, *rle["size"])
    return mu.decode(rle)


def gt_small(anns: list[dict]) -> np.ndarray:
    """Stack independent car masks in annotation order, excluding crowd."""
    masks = [grid384(decode(a)) for a in anns if not a["iscrowd"]]
    return np.stack(masks) if masks else np.zeros((0,384,384),dtype=np.uint8)


def main() -> None:
    """Lock subsets and check that counts reproduce the data-preparation notes."""
    cv2.setNumThreads(1)
    for split, expected in [("valid",(100,871,82,961)), ("test",(200,1883,171,2352))]:
        doc, lookup = annotations(split)
        rows = []
        for im in doc["images"]:
            anns = lookup[im["id"]]
            inds = [x["id"] for x in anns if not x["iscrowd"]]
            links = [[inds[i],inds[j]] for i,j in pairs(gt_small(anns))]
            rows.append({"image_id": im["id"], "file": im["file_name"], "cars":len(inds), "pairs":links})
        counts = (len(rows), sum(x["cars"] for x in rows),sum(bool(x["pairs"]) for x in rows),
                  sum(len(x["pairs"]) for x in rows))
        print(split, counts, flush=True)
        if counts != expected:
            raise ValueError("Different ID map or resampling convention")
        path = RUNS / f"{split}_pairs.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != rows:
                raise ValueError("Existing subset differs")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as handle:
                json.dump(rows, handle, separators=(",", ":"))


if __name__ == "__main__":
    main()

