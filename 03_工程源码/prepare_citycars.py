"""从两个官方 Cityscapes ZIP 离线生成 RF-DETR 的单类 car 实例分割子集。"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image


def index(z, folder, suffix):
    # 只接受官方目录结构。不会把包内路径直接用于写盘。
    pattern = re.compile(
        rf"(?:[A-Za-z0-9_-]+/)*{folder}/(train|val)/([A-Za-z0-9_-]+)/"
        rf"([A-Za-z0-9_-]+_[0-9]{{6}}_[0-9]{{6}})_{suffix}\.png"
    )
    files = {}
    for entry in z.infolist():
        name = entry.filename.replace("\\", "/")
        if name.startswith("/") or ".." in name.split("/") or ":" in name:
            raise ValueError(f"压缩包中发现不安全的路径：{name}")
        m = pattern.fullmatch(name)
        if not m:
            continue
        split, city, key = m.groups()
        if key.rsplit("_", 2)[0] != city or len(key) > 120 or entry.file_size > 64 * 1024**2:
            raise ValueError(f"图像名称或文件大小异常：{name}")
        if key.lower() in files:
            raise ValueError(f"图片编号重复：{key}")
        files[key.lower()] = (split, key, entry)
    if not files:
        raise ValueError(f"找不到 {folder}/train 或 val 的 *_{suffix}.png，请检查压缩包。")
    return files


def partitions(images, labels, preset, seed):
    # 以文件编号和种子决定顺序，避免依赖 ZIP 内部排列、操作系统及随机库版本。
    def ranked(split):
        ids = [k for k in images if images[k][0] == split]
        for k in ids:
            if k not in labels or images[k][:2] != labels[k][:2]:
                raise ValueError(f"缺少对应的实例标注或划分不一致：{k}")
        return sorted(ids, key=lambda k: hashlib.sha256(f"{seed}/{split}/{k}".encode()).digest())

    nt, nd, ne = (32, 8, 0) if preset == "smoke" else (600, 100, 200)
    source = ranked("train")
    holdout = ranked("val") if ne else []
    if len(source) < nt + nd or len(holdout) < ne:
        raise ValueError(f"需要至少 {nt + nd} 张官方 train 图和 {ne} 张官方 val 图。")
    # 从同一随机序列的两端取图。相同种子下，试跑集分别是正式集的前缀。
    result = {"train": source[:nt], "valid": source[::-1][:nd]}
    if ne:
        result["test"] = holdout[:ne]
    if len(set().union(*result.values())) != nt + nd + ne:
        raise ValueError("不同划分存在同名图片，请检查输入。")
    return result


def encode(ann, value):
    # COCO 非压缩 RLE 按列扫描，从连续背景的长度开始。首像素为前景时首段为 0。
    mask = ann == value
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    bbox = [int(xs[0]), int(ys[0]), int(xs[-1] - xs[0] + 1), int(ys[-1] - ys[0] + 1)]
    flat = mask.ravel(order="F")
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(edges, prepend=0, append=flat.size).tolist()
    if flat[0]:
        counts.insert(0, 0)
    area = sum(counts[1::2])
    if area <= 0 or area != int(np.count_nonzero(mask)) or sum(counts) != flat.size:
        raise ValueError("掩膜编码校验失败。")
    return {"category_id": 1, "bbox": bbox, "area": area, "iscrowd": int(value == 26),
            "segmentation": {"size": list(ann.shape), "counts": counts}}


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, separators=(",", ":"))
        file.write("\n")


def convert(args):
    out = args.out.absolute()
    if os.path.lexists(out):
        raise ValueError(f"拒绝覆盖已有目录或文件，请为 --out 指定新路径：{out}")
    with ZipFile(args.images) as zi, ZipFile(args.labels) as zl:
        images = index(zi, "leftImg8bit", "leftImg8bit")
        labels = index(zl, "gtFine", "gtFine_instanceIds")
        plan = partitions(images, labels, args.preset, args.seed)
        image_bytes = sum(images[k][2].file_size for ids in plan.values() for k in ids)
        out.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(out.parent).free
        print(f"所选原图约 {image_bytes / 1024**2:.1f} MiB，磁盘可用 {free / 1024**2:.1f} MiB。")
        if free < image_bytes + 128 * 1024**2:
            raise ValueError("磁盘空间不足。除原图外，脚本还为标注等预留 128 MiB。")
        info = {"preset": args.preset, "seed": args.seed, "category": "car",
                "source_image_bytes": image_bytes, "splits": {}}
        img_id = ann_id = 0
        # 成功写完全部数据后再发布到新目录，异常时自动清除本次临时内容。
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".citycars-") as tmp:
            stage = Path(tmp) / "ready"
            stage.mkdir()
            for split, keys in plan.items():
                dest = stage / split
                dest.mkdir()
                coco = {"images": [], "annotations": [],
                        "categories": [{"id": 1, "name": "car", "supercategory": "vehicle"}]}
                stats = {"source": images[keys[0]][0], "images": len(keys), "cars": 0,
                         "crowd_masks": 0, "no_car_pixels": 0, "two_or_more_cars": 0}
                for i, key in enumerate(keys, 1):
                    _, stem, entry = images[key]
                    filename = stem + "_leftImg8bit.png"
                    raw = zi.read(entry)
                    with Image.open(io.BytesIO(raw), formats=["PNG"]) as im:
                        w, h = im.size
                        im.verify()
                    with Image.open(io.BytesIO(zl.read(labels[key][2])), formats=["PNG"]) as lab:
                        if lab.size != (w, h) or lab.mode not in ("I", "I;16", "I;16B", "I;16L"):
                            raise ValueError(f"标注尺寸不匹配或并非 16 位实例 ID 图：{stem}")
                        ids = np.asarray(lab, dtype=np.int32)
                    img_id += 1
                    coco["images"].append({"id": img_id, "file_name": filename, "width": w, "height": h})
                    cars = np.unique(ids[(ids >= 26000) & (ids < 27000)]).tolist()
                    crowd = bool(np.any(ids == 26))
                    stats["cars"] += len(cars)
                    stats["crowd_masks"] += int(crowd)
                    stats["no_car_pixels"] += int(not cars and not crowd)
                    stats["two_or_more_cars"] += int(len(cars) >= 2)
                    for value in cars + ([26] if crowd else []):
                        ann_id += 1
                        coco["annotations"].append({"id": ann_id, "image_id": img_id, **encode(ids, value)})
                    with (dest / filename).open("xb") as file:
                        file.write(raw)
                    if i % 50 == 0:
                        print(f"{split} 已完成 {i}/{len(keys)}", flush=True)
                write_json(dest / "_annotations.coco.json", coco)
                print(f"{split}：{len(keys)} 张，独立汽车 {stats['cars']} 辆，群组掩膜 {stats['crowd_masks']} 张，"
                      f"无汽车像素 {stats['no_car_pixels']} 张，至少两辆独立汽车 {stats['two_or_more_cars']} 张。")
                info["splits"][split] = {**stats, "files": [x["file_name"] for x in coco["images"]]}
            write_json(stage / "manifest.json", info)
            if os.path.lexists(out):
                raise ValueError(f"目标目录已经存在：{out}")
            stage.rename(out)
    print(f"已完成，抽样清单和统计位于 {out / 'manifest.json'}。")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", required=True, type=Path, help="leftImg8bit_trainvaltest.zip")
    p.add_argument("--labels", required=True, type=Path, help="gtFine_trainvaltest.zip")
    p.add_argument("--out", required=True, type=Path, help="新的输出目录，不会覆盖已有目录")
    p.add_argument("--preset", required=True, choices=["smoke", "main"], help="试跑 32/8 或正式 600/100/200")
    p.add_argument("--seed", type=int, default=42, help="抽样种子，默认 42")
    try:
        convert(p.parse_args())
    except (BadZipFile, ValueError, OSError, SyntaxError, RuntimeError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
