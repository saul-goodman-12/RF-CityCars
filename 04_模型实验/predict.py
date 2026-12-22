"""离线执行已训练的 RF-DETR 汽车实例分割和可选的逐车细化。无训练入口。"""
from __future__ import annotations

import argparse
import contextlib
import csv
from dataclasses import replace
import hashlib
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "03_工程源码"
WEIGHTS = ROOT / "weights"
HASHES = {
    "B42": "838a12b76144cc17539d8df34c33804a6426a0c830b2384bb1999a24d6cf8675",
    "T672": "66e76481c8a63f2b66a1522ab6695793e3657e9a430a36940df72d451bb6e6d4",
    "RGB42": "c3b9abff246ebb11921926dc8afc07d7905bbaaf11b5f850fdc9169e1a4f5d77",
    "RGB73": "7a40d31a3d22c334f90c9bdec7d2dd488bef06dcf1b5935934ed32d188aef4ff",
    "RGB101": "c10fb639e5f26584a89526c67e1be4fb4111f0076853c103679c294c4fd7566a",
    "Shape42": "581f9f6e20a2450740474f78809bf93e8b894f2f2056308a3858a1a96613cd6d",
    "Shape73": "cdce5a6526f71c51c3cc52d875fe20174d35d7e48dab304970ca1a5f54de52db",
    "Shape101": "b80a80a5256cf83b7bbcd68f1fd477684f0eb6a3231a0ffcd763b696ae65c969",
    "Rival42": "2bf0ea79392ab8bba5f937c55a1b9ce09526ffa8138e9c3984a437c7d2bf61b5",
    "Rival73": "b017a5880c68bfd32afecdfdd5a5b1363504736e8756517822aca0107ca46d86",
    "Rival101": "2af3f78f5ee52fdd62dabcbbb9deaa4a4da58e39bf972a3964209a46c088f9e3",
}
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="单张照片或目录（只取该层图片）")
    p.add_argument("--model", type=int, choices=[384, 672], default=384, help="训练边长，默认 384")
    p.add_argument("--size", type=int, choices=[384, 672, 864], help="推理边长，默认与训练边长相同")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="默认优先使用 CUDA")
    p.add_argument("--repeat", type=int, default=1, help="每张图每种方案正式计时次数，默认 1")
    p.add_argument("--threshold", type=float, default=0.40, help="仅改变画图和展示计数的分数门槛，默认 0.40")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--baseline-only", action="store_true", help="只执行直接推理，不加载细化器")
    modes.add_argument("--head", default="RGB42", choices=list(HASHES)[2:], help="细化器权重，默认 RGB42")
    p.add_argument("--max-side", type=int, default=2400, help="照片长边上限，默认 2400。0 表示不限制。")
    p.add_argument("--limit", type=int, help="按照文件名排序，最多读取多少张照片")
    p.add_argument("--output", type=Path, default=ROOT / "my_runs", help="每次在指定目录下新建独立子目录")
    a = p.parse_args()
    if not (0 <= a.threshold <= 1) or a.repeat < 1 or (a.limit is not None and a.limit < 1):
        p.error("threshold 应在 0 至 1 之间，repeat 和 limit 应为正整数")
    if a.max_side < 0:
        p.error("--max-side 必须为非负整数")
    a.size = a.size or a.model
    a.detector = "B42" if a.model == 384 else "T672"
    a.input = a.input.resolve()
    if a.input.is_dir():
        files = sorted(a.input.iterdir(), key=lambda f: f.name.casefold())
    else:
        files = [a.input]
    a.files = [f for f in files if f.is_file() and f.suffix.lower() in SUFFIXES][:a.limit]
    if not a.files:
        p.error("未找到支持的图片。请指定已有的照片或包含图片的目录（PNG、JPEG、BMP、WebP）。")
    if not (SOURCE / "src/rfdetr/__init__.py").is_file():
        p.error("缺少 03_工程源码，请先完整解压组内包。")
    a.weights = [a.detector] + ([] if a.baseline_only else [a.head])
    for name in a.weights:
        path = WEIGHTS / (name + ".pt")
        if not path.is_file():
            p.error(f"缺少 {path}。请按 04_模型实验/README.md 将 v4 主包内对应权重复制到 weights。")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != HASHES[name]:
                p.error(f"{path.name} 与实验记录不符，请检查是否下载完整。")
    return a


if __name__ == "__main__":
    args = options()  # 无需安装深度学习依赖也能查看 --help 和检查输入
    print("本地权重校验通过，正在加载推理环境…", flush=True)

sys.path[:0] = [str(SOURCE / "src"), str(SOURCE)]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
try:
    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from pycocotools import mask as mask_api
    from rfdetr.config import RFDETRSegSmallConfig
    from rfdetr.datasets.coco import make_coco_transforms_square_div_64
    from rfdetr.models import MODEL_DEFAULTS, PostProcess, build_model_from_config
    from rfdetr.utilities.tensors import NestedTensor

    from citycars_lab.encoding import pack_image
    from citycars_refine.apply import fixed_detections
    from citycars_refine.head import Refinement, inputs
    from citycars_refine.native import adjust, native_patches
    from citycars_refine.roi import SCORE, paste
    from citycars_tools.fast import adjust_rgb
except ImportError as exc:
    raise SystemExit(f"环境导入失败，请按组内说明安装项目依赖并使用对应的 Python。{exc}") from exc


def load_state(net, name):
    # 每个文件都是完整的参数字典。加载前已核验原机摘要，禁止部分加载。
    state = torch.load(WEIGHTS / (name + ".pt"), map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)


def serialize(raw, iid):
    """沿用 citycars_lab.predict.serialize 的 16 张掩膜分批编码，避免加载训练环境。"""
    result = []
    for idx in torch.where(raw["labels"] == 0)[0].split(16):
        if len(idx):
            result.extend(pack_image(iid, 0, raw["labels"][idx].cpu().numpy(),
                                     raw["scores"][idx].float().cpu().numpy(),
                                     raw["boxes"][idx].float().cpu().numpy(),
                                     raw["masks"][idx, 0].cpu().numpy()))
    return result


class Predictor:
    def __init__(self, a):
        cuda = torch.cuda.is_available()
        if a.device == "cuda" and not cuda:
            raise ValueError("CUDA 不可用，请检查环境或指定 --device cpu")
        self.device = "cuda" if cuda and a.device != "cpu" else "cpu"
        self.bf16 = self.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        torch.set_float32_matmul_precision("high" if self.bf16 else "highest")
        torch.backends.cudnn.benchmark = False
        # 两次训练共用同一 32 × 32 的位置编码表。只改变校验预处理的输入边长。
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="RFDETRSegSmallConfig was instantiated with pretrain_weights=None.*")
            mc = RFDETRSegSmallConfig(num_classes=1, pretrain_weights=None, group_detr=1,
                                       freeze_encoder=True, device=self.device, resolution=384)
            self.model = build_model_from_config(mc, defaults=replace(MODEL_DEFAULTS, force_no_pretrain=True))
        load_state(self.model, a.detector)
        self.model.eval().to(self.device)
        self.postprocess = PostProcess(num_select=100)
        self.transform = make_coco_transforms_square_div_64("val", a.size, scale_jitter=False)
        self.head = None
        self.mode = a.head.rstrip("0123456789").lower()
        if not a.baseline_only:
            self.head = Refinement()
            load_state(self.head, a.head)
            self.head.eval().to(self.device, memory_format=torch.channels_last)

    def detect(self, photo):
        x = self.transform(photo, None)[0][None].to(self.device)
        pad = torch.zeros((1, *x.shape[2:]), dtype=torch.bool, device=self.device)
        size = torch.tensor([[photo.height, photo.width]], device=self.device)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if self.bf16 else contextlib.nullcontext()
        with amp:
            out = self.model(NestedTensor(x, pad))
            return self.postprocess(out, size)[0]

    def refine(self, raw, rgb):
        if self.bf16:
            fn = adjust_rgb if self.mode == "rgb" else adjust
            return fn(raw, rgb, self.head, self.mode)
        # 原加速路径固定 CUDA BF16。CPU 或旧显卡复用同一选区、特征和写回规则，改用 FP32。
        idx = torch.where((raw["labels"] == 0) & (raw["scores"].float() >= SCORE))[0]
        if not len(idx):
            return 0
        masks = raw["masks"].index_select(0, idx)[:, 0].contiguous().cpu().numpy().view(np.uint8)
        scores = raw["scores"][idx].float().cpu().numpy()
        crops = native_patches(rgb, masks, scores, use_neighbors=self.mode == "rival")
        positions = idx.tolist()
        for start in range(0, len(crops), 32):
            group = crops[start:start + 32]
            tiles = np.stack([patch.features for patch in group])
            x, _ = inputs(torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2), self.mode)
            delta = self.head(x.contiguous(memory_format=torch.channels_last)).cpu().numpy()
            for patch, d in zip(group, delta, strict=True):
                l, t, r, b = patch.box
                updated = torch.from_numpy(paste(patch, d)[t:b, l:r]).bool()
                raw["masks"][positions[patch.index], 0, t:b, l:r].copy_(updated)
        return len(crops)

    def timed(self, photo, refine):
        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        raw = self.detect(photo)
        n = self.refine(raw, np.asarray(photo)) if refine else 0
        if self.device == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000, n


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def table(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def truth_outlines(path, size):
    """只在渲染阶段读取同名的 Cityscapes instanceIds，忽略群体标签 26。"""
    label = path.parent.parent / "labels" / path.name
    if path.parent.name != "images" or path.suffix.lower() != ".png" or not label.is_file():
        return None
    with Image.open(label) as src:
        ids = np.asarray(src)
        if src.size != size or ids.ndim != 2 or ids.dtype.itemsize < 2:
            return None
    contours = []
    for value in np.unique(ids[(ids >= 26000) & (ids < 27000)]):
        contours.extend(cv2.findContours((ids == value).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0])
    return contours


def overlay(photo, predictions, threshold, truth):
    palette = [(4, 224, 197), (255, 161, 49), (92, 171, 255), (244, 110, 155), (176, 224, 65)]
    rgb = np.array(photo)
    for i in reversed(range(len(predictions))):
        p = predictions[i]
        if p["score"] < threshold:
            continue
        color = palette[i % len(palette)]
        mask = mask_api.decode(p["segmentation"])
        pixels = mask.astype(bool)
        rgb[pixels] = (rgb[pixels] * 0.62 + np.array(color) * 0.38).astype(np.uint8)
        curves = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(rgb, curves, -1, color, 2)
    if truth:
        cv2.drawContours(rgb, truth, -1, (255, 255, 255), 1)
    return rgb


def render(engine, photo, path, folder, a, iid, original_size, image_sha256):
    # 画图单独前向，保留同一批框和置信度。RLE 编码、读标注和写盘都在计时范围外。
    raw = engine.detect(photo)
    before = serialize(raw, iid)
    results = {"baseline": before}
    if engine.head is not None:
        engine.refine(raw, np.asarray(photo))
        after = serialize(raw, iid)
        fixed_detections(before, after)
        results["refined"] = after
    del raw
    truth = truth_outlines(path, photo.size) if photo.size == original_size else None
    folder.mkdir()
    json_file(folder / "predictions.json", {"file": path.name, "image_id": iid, "image_sha256": image_sha256,
              "original_size": original_size, "processed_size": photo.size, "model": a.detector, "size": a.size,
              "head": None if a.baseline_only else a.head, **results})
    panels = []
    for method, pred in results.items():
        rgb = overlay(photo, pred, a.threshold, truth)
        Image.fromarray(rgb).save(folder / (method + ".png"))
        w = 1080
        view = cv2.resize(rgb, (w, max(1, round(photo.height * w / photo.width))), interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(view, 58, 0, 0, 0, cv2.BORDER_CONSTANT, value=(17, 42, 55))
        title = f"{a.detector} / {a.size} px" + (f" + {a.head}" if method == "refined" else " / baseline")
        cv2.putText(panel, title, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, .85, (244, 253, 250), 2, cv2.LINE_AA)
        info = ("White = GT   " if truth is not None else "") + f"Display >= {a.threshold:g}"
        cv2.putText(panel, info, (695, 37), cv2.FONT_HERSHEY_SIMPLEX, .69, (180, 231, 222), 1, cv2.LINE_AA)
        panels.append(panel)
    if len(panels) > 1:
        Image.fromarray(np.hstack(panels)).save(folder / "compare.jpg", quality=95, subsampling=0)
    return len(before), sum(p["score"] >= a.threshold for p in before), truth is not None


@torch.inference_mode()
def run(a):
    engine = Predictor(a)
    modes = [False] if a.baseline_only else [False, True]
    device = engine.device
    precision = "BF16" if engine.bf16 else "FP32"
    destination = a.output.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True, exist_ok=False)
    head = None if a.baseline_only else a.head
    print(f"{device} {precision} | {a.detector} | {head or '直接推理'} | 输入边长 {a.size} | {len(a.files)} 张", flush=True)
    logs, summary = [], []
    for index, path in enumerate(a.files, 1):
        with path.open("rb") as stream:
            image_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with Image.open(stream) as im:
                photo = ImageOps.exif_transpose(im).convert("RGB")
        original_size = photo.size
        if a.max_side and max(photo.size) > a.max_side:
            photo.thumbnail((a.max_side, a.max_side), Image.Resampling.LANCZOS)
            print(f"{path.name} 等比缩小至 {photo.size}，仅供演示，请勿与原图评分混用。", flush=True)
        if index == 1:
            for mode in modes:
                engine.timed(photo, mode)
        trials = {mode: [] for mode in modes}
        for rep in range(a.repeat):
            order = modes if (rep + index) % 2 else modes[::-1]
            for pos, mode in enumerate(order, 1):
                ms, count = engine.timed(photo, mode)
                trials[mode].append(ms)
                logs.append(dict(image=index, file=path.name, model=a.detector, size=a.size, head=head if mode else None,
                                 method="refined" if mode else "baseline", repeat=rep + 1,
                                 position=pos, crops=count, ms=ms))
        image_id = int(path.stem) if path.stem.isascii() and path.stem.isdecimal() else index
        info = render(engine, photo, path, destination / f"{index:04d}", a, image_id, original_size, image_sha256)
        print(f"{index:04d}  {path.name}  展示 {info[1]} 个候选", flush=True)
        for mode in modes:
            values = trials[mode]
            method = "refined" if mode else "baseline"
            median, p95 = np.percentile(values, [50, 95])
            summary.append(dict(image=index, file=path.name, model=a.detector, size=a.size, head=head if mode else None,
                                method=method, device=device, precision=precision, repeats=a.repeat,
                                median_ms=float(median), p95_ms=float(p95), car_candidates=info[0],
                                display_threshold=a.threshold, shown=info[1], has_outlines=info[2]))
            print(f"      {method:<10} 中位数 {median:.2f} ms    P95 {p95:.2f} ms", flush=True)
    table(destination / "timing.csv", logs)
    table(destination / "summary.csv", summary)
    json_file(destination / "run.json", {
        "detector": a.detector, "training_size": a.model, "inference_size": a.size,
        "refiner": head, "display_threshold": a.threshold, "max_side": a.max_side,
        "refiner_threshold": None if a.baseline_only else 0.20, "files": len(a.files),
        "device": device, "precision": precision, "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "weights_sha256": {key: HASHES[key] for key in a.weights},
        "repeats": a.repeat,
        "计时": "首图每方案预热一次，随后逐图轮换方案。解码后 RGB 到原图掩膜，CUDA 同步，不计读盘、模型加载、RLE、渲染和保存。",
        "图例": "同色为同一候选，白线为可选的人工标注。仅改变掩膜，框与得分固定。全部汽车候选保存在 predictions.json。",
        "限制": "本机计时与原报告样本及协议可能不同。P95 为逐图耗时分位数，单次计时不代表稳定性能。展示数不能当作真阳性数。",
    })
    print("已保存至", destination)
    if a.repeat == 1:
        print("每种方案只计时一次。比较耗时建议加 --repeat 8。")


if __name__ == "__main__":
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(f"推理失败：{error}") from error
