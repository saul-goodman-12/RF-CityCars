# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Convert exactly the 300 previously reserved official val images after locking the study."""
import argparse
import hashlib
import io
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from prepare_citycars import encode, index, write_json
from .data import verify_images
from .lock import NAMES_SHA, require_membership, verify
from .plans import LABELS, MAIN, RUN, read, sha

IMAGE_ARCHIVE = "leftImg8bit_trainvaltest.zip"
LABEL_ARCHIVE = "gtFine_trainvaltest.zip"


def car_ids(pixels: np.ndarray) -> list[int]:
    """Map native Cityscapes instance IDs to the single car category, keeping crowd distinct."""
    codes = np.unique(pixels[(pixels >= 26000) & (pixels < 27000)]).tolist()
    if np.any(pixels == 26):
        codes.append(26)
    return codes


def check_existing() -> dict:
    """Verify the provenance of a completed conversion without silently falling back to another split."""
    proof = read(RUN / "confirm" / "proof.json")
    if (proof["lock"] != sha(RUN / "lock.json") or proof["names"] != NAMES_SHA
            or proof["labels_sha256"] != sha(RUN / "confirm" / LABELS)):
        raise ValueError("Incompatible confirmation data")
    image_names = [x["file_name"] for x in read(RUN / "confirm" / LABELS)["images"]]
    if (hashlib.sha256("\n".join(image_names).encode()).hexdigest() != NAMES_SHA
            or len(proof["files"]) != 300 or any(
                sha(RUN / "confirm" / name) != proof["files"][name] for name in image_names)):
        raise ValueError("Missing or changed confirmation images")
    return proof


def convert(archives: Path) -> dict:
    """Reject repeated files or duplicate content. Stage on the D: volume and publish a valid dataset only."""
    verify()
    dest = RUN / "confirm"
    if dest.exists():
        return check_existing()
    splits = read(MAIN / "manifest.json")["splits"]
    names = {p for rec in splits.values() for p in rec["files"]}
    if len(names) != 900:
        raise ValueError("Unexpected original dataset membership")
    prior = {sha(MAIN / s / f) for s, rec in splits.items() for f in rec["files"]}
    doc = {"images": [], "categories": [{"id": 1, "name": "car", "supercategory": "vehicle"}],
           "annotations": []}
    digests = {}
    with (ZipFile(archives / IMAGE_ARCHIVE) as zi, ZipFile(archives / LABEL_ARCHIVE) as zl,
          tempfile.TemporaryDirectory(dir=RUN, prefix="staging_") as tmp):
        stage = Path(tmp) / "confirm"
        stage.mkdir()
        imgs = index(zi, "leftImg8bit", "leftImg8bit")
        labs = index(zl, "gtFine", "gtFine_instanceIds")
        candidates = sorted([k for k in imgs if imgs[k][0] == "val"],
                            key=lambda k: hashlib.sha256(f"42/val/{k}".encode()).digest())
        ordered = [imgs[k][1] + "_leftImg8bit.png" for k in candidates]
        chosen = require_membership(ordered, splits["test"]["files"])
        for n, (key, filename) in enumerate(zip(candidates[200:], chosen), 1):
            if imgs[key][:2] != labs[key][:2] or filename in names or Path(filename).name != filename:
                raise ValueError("Mismatched ZIP keys or reused file")
            raw = zi.read(imgs[key][2])
            digest = hashlib.sha256(raw).hexdigest()
            if digest in prior or digest in digests.values():
                raise ValueError("Identical PNG content detected in another frame")
            digests[filename] = digest
            with Image.open(io.BytesIO(raw), formats=["PNG"]) as im:
                w, h = im.size
                if (w, h) != (2048, 1024):
                    raise ValueError("Unexpected image size")
                im.verify()
            with Image.open(io.BytesIO(zl.read(labs[key][2])), formats=["PNG"]) as lab:
                if lab.size != (w, h) or lab.mode not in ("I", "I;16", "I;16B"):
                    raise ValueError("Expected native 16-bit annotation")
                pixels = np.asarray(lab, np.int32)
            image_id = 900 + n
            doc["images"].append({"id": image_id, "file_name": filename, "height": h, "width": w})
            for code in car_ids(pixels):
                doc["annotations"].append({"id": len(doc["annotations"])+1, "image_id": image_id,
                                           **encode(pixels, code)})
            with (stage / filename).open("xb") as f:
                f.write(raw)
            if n % 50 == 0:
                print("Converted", n, "of", len(chosen), flush=True)
        verify_images(doc, names)
        write_json(stage / LABELS, doc)
        group = sum(a["iscrowd"] for a in doc["annotations"])
        proof = {"source": "Cityscapes val, sorted positions 201-500", "frames": len(digests),
                 "prior_frames": len(names), "filename_overlap": 0, "png_hash_overlap": 0,
                 "cars": len(doc["annotations"])-group, "crowds": group, "files": digests,
                 "lock": sha(RUN / "lock.json"), "names": NAMES_SHA, "labels_sha256": sha(stage / LABELS)}
        write_json(stage / "proof.json", proof)
        stage.rename(dest)
    return check_existing()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Folder containing the original image/annotation ZIPs")
    result = convert(parser.parse_args().archives)
    print({k: v for k, v in result.items() if k != "files"})
