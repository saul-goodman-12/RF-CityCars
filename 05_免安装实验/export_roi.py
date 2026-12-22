"""Rebuild the offline car-refiner demonstration without training.

Inputs are the licensed KITTI examples and the local course-model folder
containing predict.py, weights/ and a sibling 03_工程源码/. No private photos or
Cityscapes files are used. See samples/ for the original image credits.
The export contains the nine-channel heads' floating-point parameters, the
six recorded input planes per car, and independent instance masks for display.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
from pathlib import Path
import sys

HEADS = ("Shape42", "RGB42", "Rival42")
SIDE = 128


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", required=True, type=Path, help="directory containing predict.py and weights/")
    p.add_argument("--samples", required=True, type=Path, help="KITTI root with images/ and labels/ (car instance IDs in 26000..26999)")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "roi-data.js")
    p.add_argument("--reference", type=Path, help="optional local PyTorch numerical parity test directory")
    p.add_argument("--count", type=int, default=5)
    return p.parse_args()


def encoded(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def read_model(name):
    path = pred.WEIGHTS / (name + ".pt")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pred.HASHES[name]:
            raise ValueError(f"Model checksum mismatch: {name}")
    net = pred.Refinement().eval()
    pred.load_state(net, name)
    return net


def pack(net):
    # Each 3x3 convolution is stored in blocks of eight output channels.
    # That layout keeps the inner loop in roi-engine.js contiguous.
    blocks = []
    for name, weight in net.state_dict().items():
        x = weight.detach().cpu().numpy()
        if x.ndim == 4 and name != "last.weight":
            cout, cin, h, w = x.shape
            assert (h, w) == (3, 3) and cout % 8 == 0
            x = x.reshape(cout//8, 8, cin, 3, 3).transpose(0, 3, 4, 2, 1)
        blocks.append(x.reshape(-1))
    params = np.concatenate(blocks).astype("<f4")
    assert params.size == 228129
    return encoded(params)


def select(engine, root, count):
    # Select on baseline confidence, overlap and object size only. Neither
    # refined predictions nor the labels are given to the detector/refiner.
    candidates = []
    for image in sorted((root / "images").glob("*.png")):
        label = root / "labels" / image.name
        if not label.is_file():
            continue
        with Image.open(image) as f:
            rgb = f.convert("RGB")
        with Image.open(label) as f:
            gt = np.array(f)
        if gt.ndim != 2 or gt.shape != (rgb.height, rgb.width):
            raise ValueError(f"Label shape mismatch for {image.name}")
        ids = np.unique(gt[(26000 <= gt) & (gt < 27000)])
        if not len(ids):
            continue
        raw = engine.detect(rgb)
        positions = torch.where((raw["labels"] == 0) & (raw["scores"] >= pred.SCORE))[0]
        if not len(positions):
            continue
        scores = raw["scores"][positions].float().numpy()
        masks = raw["masks"].index_select(0, positions)[:, 0].contiguous().numpy().view(np.uint8)
        patches = pred.native_patches(np.asarray(rgb), masks, scores, use_neighbors=True)
        for patch in patches:
            left, top, right, bottom = patch.box
            mask = masks[patch.index] > 0
            area = int(mask.sum())
            if area < 350 or min(right-left, bottom-top) < 22 or scores[patch.index] < .4:
                continue
            match = []
            for car in ids:
                true = gt == car
                isect = int((mask & true).sum())
                union = area + int(true.sum()) - isect
                match.append((isect / union, int(car)))
            overlap, car_id = max(match)
            if overlap < .5:
                continue
            truth_full = (gt == car_id).astype(np.uint8)
            crop = truth_full[top:bottom, left:right]
            if crop.sum() < .93 * truth_full.sum():
                continue
            truth = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST_EXACT)
            raw6 = patch.features.copy()
            neighbors = int((raw6[:, :, 5] > 0).sum())
            info = dict(file=image.name, id=car_id, score=float(scores[patch.index]),
                        query=int(positions[patch.index]), box=list(map(int, patch.box)),
                        detectorIoU=overlap, neighbors=neighbors)
            rank = min(1.0, area/6000)*.5 + min(1.0, neighbors/600)*.3 + float(scores[patch.index])*.2
            candidates.append((rank, info, raw6, truth))
    if not candidates:
        raise ValueError("No matched KITTI car instances. Check labels and the class encoding.")
    # Span the range of detector mask overlaps instead of taking only the
    # largest and most confident cars. Do not rank on refinement accuracy.
    targets = np.linspace(.55, .95, count)
    selected, files, instances = [], set(), set()
    for target in targets:
        available = [item for item in candidates if (item[1]["file"], item[1]["id"]) not in instances]
        if not available:
            break
        _, info, raw6, truth = min(available, key=lambda item:
            abs(item[1]["detectorIoU"]-target) + .10*(item[1]["file"] in files) - .06*item[0])
        selected.append((info, raw6, truth))
        instances.add((info["file"], info["id"]))
        files.add(info["file"])
    return selected


def export(a):
    sys.path.insert(0, str(a.models.resolve()))
    global pred, np, torch, cv2, Image
    pred = importlib.import_module("predict")
    np, torch, cv2, Image = pred.np, pred.torch, pred.cv2, pred.Image
    if Path(pred.__file__).resolve() != (a.models / "predict.py").resolve():
        raise ValueError("Wrong predict.py")
    if a.count < 1:
        raise ValueError("count must be positive")
    model = pred.WEIGHTS / "B42.pt"
    with model.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == pred.HASHES["B42"]
    with torch.inference_mode():
        engine = pred.Predictor(argparse.Namespace(device="cpu", detector="B42", head="RGB42", baseline_only=True, size=384))
        heads = {name: read_model(name) for name in HEADS}
        selected = select(engine, a.samples.resolve(), a.count)
        records = []
        if a.reference:
            a.reference.mkdir(exist_ok=True, parents=True)
        for idx, (info, raw6, truth) in enumerate(selected):
            print(idx, info, flush=True)
            records.append({**info, "raw": encoded(raw6), "gt": encoded(truth)})
            if a.reference:
                tensor = torch.from_numpy(raw6).permute(2, 0, 1).unsqueeze(0)
                for name, net in heads.items():
                    x, signed = pred.inputs(tensor, name[:-2].lower())
                    delta = net(x)[0].numpy()
                    prior = np.maximum(.125, np.abs(signed[0].numpy())) * np.where(raw6[:, :, 3] > 127, 1., -1.).astype(np.float32)
                    ref = (delta + prior > 0).astype(np.uint8)
                    ref.tofile(a.reference / f"{idx}_{name}.u8")
                    delta.astype("<f4").tofile(a.reference / f"{idx}_{name}.f32")
        obj = {"format": 1, "side": SIDE, "detector": "B42", "size": 384,
               "sourceHashes": {key: pred.HASHES[key] for key in ("B42", *HEADS)},
               "heads": {key: pack(net) for key, net in heads.items()}, "samples": records}
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text("/* KITTI crops and labels. CC BY-NC-SA 3.0. Geiger, Lenz et al. https://www.cvlibs.net/datasets/kitti/ */\n"
                         "globalThis.CAR_ROI_ARCHIVE=" + json.dumps(obj, separators=(",", ":"), allow_nan=False) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    export(args())
