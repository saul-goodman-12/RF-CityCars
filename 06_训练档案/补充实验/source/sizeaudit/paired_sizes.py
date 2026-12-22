"""Recompute paired mask AP differences from existing B, C and D caches.

Use the original project's Python environment. No training or GPU required.
Example: python paired_sizes.py --project ./03_工程源码
Writes a Markdown table to standard output. No project data are modified.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from pycocotools import mask as mu
from pycocotools.cocoeval import COCOeval


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    root = parser.parse_args().project.resolve(strict=True)
    sys.path.insert(0, str(root))
    from citycars_lab.metrics import _as_coco, _block, ap_from_images, bootstrap
    from citycars_lab.protocol import DIR, DATA, ROOT, sha256
    from citycars_lab.score import load_cache

    if root != ROOT:
        raise RuntimeError("Unexpected source tree")
    report = read(DIR / "results_frozen_test/results.json")
    gt = DATA / "test/_annotations.coco.json"
    protocol = DIR / "protocol.json"
    assert sha256(protocol) == report["protocol_sha256"]
    assert sha256(gt) == read(protocol)["plan"]["gt_sha256"]["test"]
    raw = read(gt)
    ids = sorted(x["id"] for x in raw["images"])
    assert len(set(ids)) == len(ids) == 200 and report["split"] == "test" and not report["preview"]
    areas = [ann["area"] for ann in raw["annotations"] if not ann["iscrowd"]]
    assert len(areas) == 1883 and not set(areas).intersection({1024,9216})
    groups = ["小", "中", "大"]
    blocks = {k: {} for k in groups}
    points = {}
    for arm in "BCD":
        base = DIR / "pred_frozen_test" / arm
        meta = read(base.with_suffix(".json"))
        assert meta["predictions_sha256"] == report["prediction_hashes"][arm]
        pred = load_cache(base.with_suffix(".jsonl"), meta, ids)
        detections = [dict(d, id=i, area=int(mu.area(d["segmentation"])), iscrowd=0)
                      for i, d in enumerate(pred, 1)]
        with contextlib.redirect_stdout(io.StringIO()):
            truth = _as_coco({**raw, "annotations": [a.copy() for a in raw["annotations"]]})
            estimates = _as_coco({**raw, "annotations": detections})
            evaluator = COCOeval(truth, estimates, "segm")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        assert evaluator.params.areaRngLbl == ["all", "small", "medium", "large"]
        assert list(evaluator.params.imgIds) == ids and evaluator.params.maxDets[-1] == 100
        assert abs(evaluator.stats[0] - report["models"][arm]["all"]["mask"]["AP"]) < 1e-10
        points[arm] = evaluator.stats[3:6]*100
        for j, group in enumerate(groups, 1):
            per_image = {}
            for i, iid in enumerate(ids):
                b = _block(evaluator.evalImgs[j*len(ids)+i])
                # Discard only detections ignored at all ten IoU thresholds.
                keep = (b["tp"] | b["fp"]).any(axis=0)
                per_image[iid] = dict(n=b["n"], scores=b["scores"][keep],
                                      tp=b["tp"][:,keep], fp=b["fp"][:,keep])
            assert abs(ap_from_images(list(per_image.values())) - evaluator.stats[j+2]) < 1e-10
            blocks[group][arm] = per_image

    def diff(stat):
        lo, hi = [100*x for x in stat["interval"]]
        return f'{stat["estimate"]*100:+.3f} [{lo:+.3f}, {hi:+.3f}]'

    print("# 汽车掩膜 AP 按尺寸复核｜12 月 17 日原留出集\n")
    print("在这 200 张图上，相对原始损失 B，D 的三个尺寸分组差值区间都包含零。"
          "无法据此认定 D 稳定提升了小车分割或损害了大车分割。区间跨零也不能证明两种方法等效。\n")
    print("| 尺寸 | 车数 | B | C | D | D−B 与 95% 区间 | D−C 与 95% 区间 |")
    print("|:---|---:|---:|---:|---:|---:|---:|")
    for i, group in enumerate(groups):
        table = bootstrap(blocks[group],ids,draws=1000,seed=1217)
        count = sum(b["n"] for b in blocks[group]["B"].values())
        values = " | ".join(f"{points[arm][i]:.3f}" for arm in "BCD")
        print(f'| {group} | {count} | {values} | {diff(table["D-B"])} | {diff(table["D-C"])} |')
    print("\nB 是微调基线，C 是整圈加权，D 是相邻加权。AP 用 0–100 计，差值按未舍入数据计算。"
          "按原图可见掩膜面积分组，分界为 1,024 和 9,216 像素，本批没有恰好位于分界的独立车辆。")
    print("\n复用已冻结的逐图预测，使用 COCOeval 匹配并复核各档原始 AP。按整图配对有放回抽样 1,000 次，"
          "种子为 1217，区间取差值的 2.5% 和 97.5% 分位数。此次分组为事后分析，区间未做多重比较校正，"
          "不含重新训练的随机波动。结果仅针对已有训练权重，不涵盖 12 月 18 日的补点或原图细化实验。")
    print("\n## 如何复算\n\n在原实验机上将同包脚本放在当前文件夹，打开 PowerShell 运行以下命令。"
          "需要原项目、原留出集标注及保存的 B/C/D 预测。脚本只读，不启动训练。\n")
    print("~~~powershell\n& 'python' -B -X utf8 ./" 
          "paired_sizes.py --project ./03_工程源码\n~~~")


if __name__ == "__main__":
    main()
