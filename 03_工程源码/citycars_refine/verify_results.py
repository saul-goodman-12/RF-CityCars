# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Cross-check scores, immutable detections and native image evidence independently of model training."""
import argparse
import hashlib
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from citycars_lab.geometry import boundary
from citycars_lab.metrics import evaluate, prepare
from citycars_lab.pair_metrics import group_by_image
from citycars_lab.subsets import decode
from .data import cache_rows, dataset
from .lock import verify, verify_score
from .plans import LABELS, RUN, read, sha, write


def detection_digest(rows: list[dict]) -> str:
    """Hash precisely what is required to stay unchanged, including the ordering of all queries."""
    h = hashlib.sha256()
    for r in rows:
        det = [[d["score"], d["category_id"], d["bbox"]] for d in r["predictions"]]
        h.update(json.dumps([r["image_id"], det], separators=(",", ":"), allow_nan=False).encode("ascii"))
    return h.hexdigest()


def reference_mask(gt: dict, predictions: list[dict]) -> list[float]:
    """Rebuild pycocotools inputs with its public loadRes API. No precomputed areas or boxes."""
    with redirect_stdout(StringIO()):
        truth = COCO()
        truth.dataset = {**gt, "annotations": [dict(a) for a in gt["annotations"]]}
        truth.createIndex()
        dt = truth.loadRes([{k: d[k] for k in ("image_id", "category_id", "score", "segmentation")}
                            for d in predictions])
        ev = COCOeval(truth, dt, "segm")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev.stats[:6].tolist()


def check_strips(records: list[dict]) -> int:
    """Compare the first nonempty mask per image to slow whole-frame erosion at the native grid."""
    number = 0
    for _, candidates in group_by_image(records).items():
        chosen = next((c for c in candidates if mu.area(c["segmentation"]) > 0), None)
        if chosen is None:
            continue
        expected = boundary(decode(chosen))
        actual = mu.decode(chosen["inner_strip"])
        if not np.array_equal(expected, actual):
            raise ValueError("Boundary width or erosion differs from the full-frame reference")
        number += 1
    return number


def verify_full(split: str = "confirm", preferred: str = "RGB") -> dict:
    """Reconstruct decisions on the actual independent sample. Development support is for pipeline testing."""
    cv2.setNumThreads(1)
    if split == "confirm":
        plan = verify()
        output = RUN / "final"
        preferred = plan["primary"].split("-")[0]
    elif split == "valid" and preferred in ("Shape", "RGB", "Rival"):
        output = RUN / "dev_42"
    else:
        raise ValueError("Unknown verification setting")
    report = read(output / "results.json")
    if split == "confirm":
        verify_score(report["folders"], report["draws"])
    folder, doc = dataset(split)
    if (report["annotations_sha256"] != sha(folder / LABELS) or report["split"] != split
            or report["adjacency_sha256"] != sha(output / "adjacency.json")):
        raise ValueError("Inconsistent labels")
    gt = prepare(doc)
    adjacent = {r["image_id"] for r in read(output / "adjacency.json") if r["pairs"]}
    cities = {}
    for image in doc["images"]:
        city = image["file_name"].rsplit("_", 3)[0]
        cities.setdefault(city, []).append(image["id"])
    answer = {"split": split, "frames": len(doc["images"]), "adjacent": len(adjacent),
              "gt_strips": check_strips(gt["annotations"]), "primary": preferred + "-B",
              "results_sha256": sha(output / "results.json"), "by_city": {}, "mask_reference": {}}
    base_digest = None
    for label, key in report["folders"].items():
        directory = RUN / key
        if read(directory / "meta.json") != report["metadata"][label]:
            raise ValueError("Mismatched evaluation record")
        rows = cache_rows(directory, split, doc)
        digest = detection_digest(rows)
        if base_digest is None:
            base_digest = digest
        if digest != base_digest:
            raise ValueError("The methods did not preserve every detection")
        if label not in ("B", preferred):
            continue
        predictions = [d for r in rows for d in r["predictions"]]
        scores = report["models"][label]
        m, sizes = scores["all"]["mask"], scores["sizes"]
        expected = [m[k] for k in ("AP", "AP50", "AP75")] + [sizes[k] for k in ("small", "medium", "large")]
        official = reference_mask(gt, predictions)
        np.testing.assert_allclose(official, expected, rtol=0., atol=1e-9)
        answer["mask_reference"][label] = {"COCOeval": official, "strip_checks": check_strips(predictions),
                                           "detections": len(predictions)}
        city_groups = {k: v for k, v in cities.items() if any(i in adjacent for i in v)}
        limits = {k: [i for i in v if i in adjacent] for k, v in city_groups.items()}
        # A town without any positive instance cannot be assigned a stand-alone AP.
        masks, _ = evaluate(gt, predictions, "mask", city_groups)
        bounds, _ = evaluate(gt, predictions, "boundary", limits)
        answer["by_city"][label] = {city: {"full_images": len(city_groups[city]), "adjacent_images": len(limits[city]),
                                           "mask": masks[city]["AP"], "adjacent_boundary": bounds[city]["AP"]}
                                    for city in city_groups}
        print("Verified", label, len(rows), "frames and", len(predictions), "detections", flush=True)
    answer["fixed_detection_sha256"] = base_digest
    answer["arms_checked"] = len(report["folders"])
    if split == "confirm":
        key = answer["primary"]
        intervals = report["intervals"]
        delta = intervals["boundary_adjacent"][key]
        change = intervals["mask_all"][key]
        for group, metric, contrast in (("adjacent", "boundary", delta), ("all", "mask", change)):
            compare = report["models"][preferred][group][metric]["AP"] - report["models"]["B"][group][metric]["AP"]
            if abs(compare-contrast["estimate"]) > 1.e-9 or contrast["draws"] != plan["bootstrap_draws"]:
                raise ValueError("Invalid effect calculation")
        answer["criterion_met"] = (delta["estimate"] > 0 and delta["interval"][0] > 0 and change["estimate"] >= 0)
        answer["lock"] = sha(RUN / "lock.json")
    write(output / "checks.json", answer)
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("valid", "confirm"), default="confirm")
    x = verify_full(**vars(p.parse_args()))
    print(x["primary"], x.get("criterion_met"), x["fixed_detection_sha256"])
