"""将 KITTI 车类原始标注和 predict.py 的预测匹配，导出供 metrics.js 复算的紧凑记录。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from pycocotools import mask as mu

ROOT = Path(__file__).resolve().parent
PLANS = {"B384": ("B42", 384, "RGB42"), "T672": ("T672", 672, "RGB42"),
         "T864": ("T672", 864, None)}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def ground_truth(samples):
    """KITTI 16 位 instanceIds。26 是群体，26000 至 26999 为单车，保留无车图。"""
    truth = dict(categories=[dict(id=1, name="car")], images=[], annotations=[])
    photos = sorted((samples / "images").glob("*_10.png"))
    require(photos, "samples/images 内没有 KITTI *_10.png")
    manifest = samples / "index.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        require([row["filename"] for row in rows] == [p.name for p in photos],
                "原图清单与图片目录不一致，请完整解压")
    for i, photo in enumerate(photos, 1):
        mask = samples / "labels" / photo.name
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()
        if manifest.is_file():
            require(digest == rows[i-1]["image_sha256"] and
                    hashlib.sha256(mask.read_bytes()).hexdigest() == rows[i-1]["label_sha256"],
                    f"{photo.name} 与清单中的照片或标签摘要不符")
        with Image.open(photo) as rgb, Image.open(mask) as label:
            pixels = np.asarray(label)
            w, h = rgb.size
            require(pixels.shape == (h, w) and pixels.dtype.itemsize >= 2,
                    f"{photo.name} 的标签尺寸或位深不符")
        truth["images"].append(dict(id=i, file_name=photo.name, height=h, width=w, sha256=digest))
        for value in np.unique(pixels[(pixels == 26) | ((pixels >= 26000) & (pixels < 27000))]):
            rle = mu.encode(np.asfortranarray(pixels == value, dtype=np.uint8))
            truth["annotations"].append(dict(id=len(truth["annotations"]) + 1, image_id=i,
                category_id=1, iscrowd=int(value == 26), segmentation=rle,
                area=int(mu.area(rle)), bbox=mu.toBbox(rle).tolist()))
    return truth


def read_predictions(run, truth, expected=None):
    """按文件名及原图摘要对齐。预测只取完整候选，忽略用于画图的显示门槛。"""
    paths = sorted(run.glob("*/predictions.json"))
    require(len(paths) == len(truth["images"]), f"{run.name} 样本数量与图像目录不符")
    methods = {"baseline": []}
    for photo, path in zip(truth["images"], paths):
        row = json.loads(path.read_text(encoding="utf-8-sig"))
        name, iid, w, h = photo["file_name"], photo["id"], photo["width"], photo["height"]
        require(path.parent.name == f"{iid:04d}" and row["file"] == name and row["image_id"] == iid
                and row["image_sha256"] == photo["sha256"], f"{name} 与预测文件未对齐")
        require(row["original_size"] == row["processed_size"] == [w, h], f"{name} 不是原图尺寸")
        settings = row["model"], row["size"], row["head"]
        if expected is None:
            expected = settings
        require(settings == expected and ("refined" in row) == bool(row["head"]),
                f"{name} 模型与指定方案不一致")
        if row["head"]:
            methods.setdefault("refined", [])
        for method in methods:
            require(len(row[method]) == len(row["baseline"]) <= 100, f"{name} 候选数异常")
            for p, base in zip(row[method], row["baseline"]):
                require(p["image_id"] == iid and p["category_id"] == 1
                        and 0 <= p["score"] <= 1 and p["segmentation"]["size"] == [h, w]
                        and len(p["bbox"]) == 4 and all(math.isfinite(v) for v in p["bbox"])
                        and p["bbox"] == base["bbox"] and p["score"] == base["score"],
                        f"{name} 预测格式不正确或细化改变了框与分数")
                methods[method].append({k: p[k] for k in ("image_id", "category_id", "score", "bbox", "segmentation")})
    return methods


def compact(block, iid):
    # 每个候选的 TP/FP 分别用一个 10 位整数表示。最低位对应 IoU 0.50，最高位对应 0.95。
    # 这两列在同一位都为 0 表示忽略匹配，例如命中了群体标注。
    bits = 1 << np.arange(10)
    hit, miss = bits @ block["tp"], bits @ block["fp"]
    rows = [[float(s), int(t), int(f)] for s, t, f in zip(block["scores"], hit, miss)]
    return dict(id=iid, n=int(block["n"]), d=rows)


def build(samples, run, source, expected=None):
    """对一次有完整预测的目录生成 baseline 和可选的 refined 表。"""
    sys.path.insert(0, str(Path(source).resolve()))
    from citycars_lab.metrics import evaluate

    truth = ground_truth(Path(samples))
    predictions = read_predictions(Path(run), truth, expected)
    images = truth["images"]
    ids = [im["id"] for im in images]
    require(any(not ann["iscrowd"] for ann in truth["annotations"]),
            "整批图没有单车标注，不能生成完整实验表。已生成表可选择纯空图，AP 无定义。")
    tables = {}
    for method, pred in predictions.items():
        stats, blocks = evaluate(truth, pred, "mask", {"all": ids})
        tables[method] = {Path(im["file_name"]).stem: compact(blocks[im["id"]], im["id"]) for im in images}
        r = stats["all"]
        print(f'{Path(run).name} {method} | {len(ids)} 图 | {r["positives"]} 辆 | '
              f'Mask AP {100*r["AP"]:.4f} | AP50 {100*r["AP50"]:.4f} | AP75 {100*r["AP75"]:.4f} | '
              f'TP/FP/FN @ 0.40 = {r["TP"]}/{r["FP"]}/{r["FN"]}')
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "03_工程源码", help="含 citycars_lab 的源码根目录")
    parser.add_argument("--samples", type=Path, default=ROOT / "samples", help="包含 images 与 labels 的目录")
    runs = parser.add_mutually_exclusive_group(required=True)
    runs.add_argument("--run", type=Path, help="一次运行目录，内含 0001/predictions.json 等")
    runs.add_argument("--runs", type=Path, help="含 B384、T672 和 T864 三次运行的目录")
    parser.add_argument("--out", type=Path, required=True, help="输出 JSON，不覆盖不同内容的已有文件")
    args = parser.parse_args()
    if args.run:
        tables = build(args.samples, args.run, args.source)
    else:
        tables = {k: build(args.samples, args.runs / k, args.source, v) for k, v in PLANS.items()}
    content = json.dumps(tables, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        require(args.out.read_bytes() == content, "目标已有不同内容，请换一个输出文件名")
    else:
        with args.out.open("xb") as stream:
            stream.write(content)
    print("完成", args.out)


if __name__ == "__main__":
    main()
