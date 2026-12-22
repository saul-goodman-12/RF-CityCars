"""KITTI 2015 example subset. See LICENSE.md for provenance and CC BY-NC-SA 3.0 terms.

Run with Python 3, Pillow and NumPy. The distributed labels are ready for use.
Reading the original instance maps and matching all derived pixels does not
require the detector, model predictions, network or any other dataset.
"""
from pathlib import Path
import hashlib
import csv
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def car_map(raw):
    """Keep only class 26. Instance 0 is an undifferentiated group."""
    if raw.ndim != 2 or raw.dtype.itemsize < 2:
        raise ValueError("Expected a single-channel 16-bit KITTI instance map")
    cls = raw >> 8
    idx = raw & 255
    car = cls == 26
    out = np.zeros(raw.shape, dtype=np.uint16)
    out[car & (idx == 0)] = 26
    keep = car & (idx > 0)
    out[keep] = 26000 + idx[keep].astype(np.uint16)
    return out


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected original file {path}")


def main():
    with (ROOT / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    (ROOT / "labels").mkdir(exist_ok=True)
    for row in rows:
        name = row["filename"]
        if Path(name).name != name or not name.endswith("_10.png"):
            raise ValueError("Unexpected input filename")
        img = ROOT / "images" / name
        source = ROOT / "instance" / name
        dest = ROOT / "labels" / name
        verify(img, row["image_sha256"])
        verify(source, row["instance_sha256"])
        with Image.open(source) as src:
            expected = car_map(np.asarray(src))
        if not dest.exists():
            Image.fromarray(expected).save(dest, "PNG")
        with Image.open(dest) as out:
            actual = np.asarray(out)
        if not np.array_equal(expected, actual):
            raise ValueError(f"Different label pixels in {dest}, file retained")
        ids = np.unique(actual[actual >= 26000])
        if len(ids) != int(row["cars"]):
            raise ValueError(f"Different car count for {name}")
    print(f"Verified {len(rows)} images and labels, {sum(int(r['cars']) for r in rows)} cars.")


if __name__ == "__main__":
    main()
