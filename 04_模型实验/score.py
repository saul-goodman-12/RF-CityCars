"""仅对本人用 prepare_data.py 恢复的、同一批次的原尺寸图片评分。不会运行模型。"""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent / "03_工程源码")]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def add_truth(truth, folder, record, item):
    import numpy as np
    from PIL import Image
    from pycocotools import mask as mu
    from prepare_data import read_png

    iid = item["image_id"]
    name = f"{iid}.png"
    check(item["file"] == name, "请使用 prepare_data.py 提取的原始文件名。")
    check(item.get("original_size") == item.get("processed_size") == [2048, 1024],
          f"图 {iid} 不是原尺寸输入或记录缺少尺寸，请用新版 predict.py 重新推理。")
    photo = read_png(folder / "images", name, "image", record)
    check(item.get("image_sha256") == hashlib.sha256(photo).hexdigest(),
          f"图 {iid} 的输入摘要缺失或与原图不符。请核对实际推理图片。")
    raw = read_png(folder / "labels", name, "label", record)
    with Image.open(io.BytesIO(raw)) as image:
        ids = np.asarray(image, dtype=np.int32)
    truth["images"].append(dict(id=iid, file_name=name, height=1024, width=2048))
    # car 实例逐个编码，群体标注单独交给 COCO 的 crowd 匹配规则。
    for value in np.unique(ids[((ids >= 26000) & (ids < 27000)) | (ids == 26)]):
        mask = mu.encode(np.asfortranarray(ids == value, dtype=np.uint8))
        ann = dict(id=len(truth["annotations"]) + 1, image_id=iid, category_id=1, iscrowd=int(value == 26),
                   bbox=mu.toBbox(mask).tolist(), area=int(mu.area(mask)), segmentation=mask)
        truth["annotations"].append(ann)


def collect(run, data, info):
    from prepare_data import select

    head = info["refiner"]
    methods = ["baseline"] + (["refined"] if head else [])
    check(head is None or head in {f"{m}{s}" for m in ("RGB", "Shape", "Rival") for s in (42, 73, 101)},
          "细化器名称有误。")
    check({384: "B42", 672: "T672"}.get(info["training_size"]) == info["detector"]
          and info["inference_size"] in (384, 672, 864), "检测器名称或尺寸不符。")
    paths = sorted(run.glob("*/predictions.json"))
    check(0 < len(paths) == info["files"], "预测文件数量不符。请选择单次已完成运行的目录。")
    with (run / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        summary = list(csv.DictReader(f))
    table = {(int(r["image"]), r["method"]): r for r in summary}
    check(len(table) == len(summary) == len(paths) * len(methods), "summary.csv 中有重复或缺失行。")
    records = {int(r["id"]): r for r in select("all", None)}
    truth = dict(categories=[dict(id=1, name="car")], images=[], annotations=[])
    predictions = {m: [] for m in methods}
    batch, seen = None, set()
    for idx, path in enumerate(paths, 1):
        item = load(path)
        iid = item["image_id"]
        check(type(iid) is int and iid in records and iid not in seen, f"图号 {iid} 重复或不在实验名单中。")
        seen.add(iid)
        record = records[iid]
        batch = batch or record["batch"]
        check(batch == record["batch"], "发现跨批次图片。请按批次分别推理和评分。")
        check(path.parent.name == f"{idx:04d}" and ("refined" in item) == ("refined" in methods)
              and item["model"] == info["detector"] and item["size"] == info["inference_size"]
              and item["head"] == head,
              f"图 {iid} 序号或方案与本次运行不符。")
        add_truth(truth, data / batch, record, item)
        for method in methods:
            rows, meta = item[method], table[idx, method]
            check(meta["file"] == item["file"] and meta["model"] == info["detector"]
                  and meta["head"] == (head if method == "refined" else "")
                  and int(meta["size"]) == info["inference_size"]
                  and len(rows) == len(item["baseline"]) == int(meta["car_candidates"]) <= 100,
                  f"图 {iid} 的模型、文件名或候选数与汇总不符。")
            for p, base in zip(rows, item["baseline"]):
                check(p["image_id"] == iid and p["category_id"] == 1 and 0 <= p["score"] <= 1
                      and len(p["bbox"]) == 4 and all(math.isfinite(x) for x in p["bbox"])
                      and min(p["bbox"][2:]) >= 0 and p["segmentation"]["size"] == [1024, 2048]
                      and p["bbox"] == base["bbox"] and p["score"] == base["score"],
                      f"图 {iid} 的候选、掩膜尺寸或框和分数不符。")
                p.pop("inner_strip", None)
            predictions[method].extend(rows)
    check(any(not x["iscrowd"] for x in truth["annotations"]), "这批输入中没有独立汽车标注，AP 无定义。")
    return batch, truth, predictions


def score(run, data):
    from citycars_lab.metrics import evaluate
    from prepare_data import BATCHES

    info = load(run / "run.json")
    batch, truth, predictions = collect(run, data, info)
    ids = sorted(x["id"] for x in truth["images"])
    _, first, last = BATCHES[batch]
    scope = "full" if len(ids) == last - first + 1 else "subset"
    print(f"{batch} | {len(ids)}/{last - first + 1} 张 | {info['detector']} | 推理边长 {info['inference_size']}")
    print("只比较本次相同输入的方案。不同子集不得与历史整批成绩相减。训练或开发数据不代表独立复核。")
    results = []
    for method, preds in predictions.items():
        # 与原工程共用同一个 COCO 评价入口。只评分原生分辨率的 mask 和 box，保留全部候选。
        mask = evaluate(truth, preds, "mask", {"all": ids})[0]["all"]
        box = evaluate(truth, preds, "box", {"all": ids})[0]["all"]
        result = dict(batch=batch, scope=scope, images=len(ids), cars=mask["positives"], candidates=len(preds),
                      detector=info["detector"], size=info["inference_size"], method=method,
                      head=info["refiner"] if method == "refined" else "",
                      Mask_AP=100 * mask["AP"], Mask_AP50=100 * mask["AP50"],
                      Mask_AP75=100 * mask["AP75"], Box_AP=100 * box["AP"])
        results.append(result)
        print(f"{method:<8}  Mask AP {result['Mask_AP']:.2f}  AP50 {result['Mask_AP50']:.2f}  "
              f"AP75 {result['Mask_AP75']:.2f}  Box AP {result['Box_AP']:.2f}")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
    output = run / "scores.csv"
    raw = stream.getvalue().encode("utf-8-sig")
    if output.exists():
        check(output.read_bytes() == raw, "已有 scores.csv 内容不同，已保留原文件。请另存后再运行。")
    else:
        with output.open("xb") as f:
            f.write(raw)
    print(f"分数为 0 到 100，已保存至 {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True, help="单次推理的目录，内有 run.json 和 summary.csv")
    cli.add_argument("--data", type=Path, default=ROOT / "local_data", help="提取的目录，默认脚本旁的 local_data")
    args = cli.parse_args()
    try:
        score(args.run, args.data)
    except (ImportError, OSError, ValueError, KeyError, TypeError, ArithmeticError, IndexError) as exc:
        cli.error(f"评分停止。请完整解压、安装推理依赖并准备对应批次的原图及标注。{exc}")
