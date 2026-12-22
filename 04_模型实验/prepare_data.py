"""从本人已取得的 Cityscapes 文件中按课设编号提取原图与原始实例标注。全程离线，仅用 Python 标准库。"""

import argparse
import csv
import re
import shutil
import struct
from contextlib import ExitStack
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import crc32

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "cityscapes_index.csv"
BATCHES = {
    "train600": ("train", 1, 600),
    "dev100": ("train", 601, 700),
    "early200": ("val", 701, 900),
    "main300": ("val", 901, 1200),
    "prior240": ("train", 7001, 7240),
    "fresh240": ("train", 9001, 9240),
}
SAMPLES = (1084, 1116, 1167, 9001, 9013)
TYPES = {
    "image": ("leftImg8bit", "leftImg8bit", "images"),
    "label": ("gtFine", "gtFine_instanceIds", "labels"),
}


def select(batch, ids):
    """名单用历史实验的编号，不依赖文件排序或 ZIP 解压顺序。"""
    expected = {
        i: (name, split)
        for name, (split, first, last) in BATCHES.items()
        for i in range(first, last + 1)
    }
    seen, rows = set(), {}
    with INDEX.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            i, stem = int(row["id"]), row["stem"]
            if i in rows or stem in seen or expected.get(i) != (row["batch"], row["split"]):
                raise ValueError(f"名单中有重复项或批次不符，图号 {i}")
            if not re.fullmatch(r"[a-z]+_[0-9]{6}_[0-9]{6}", stem):
                raise ValueError(f"原始编号格式异常，图号 {i}")
            rows[i] = row
            seen.add(stem)
    if expected.keys() != rows.keys():
        raise ValueError("cityscapes_index.csv 缺少记录，请重新解压。")
    if batch:
        return [r for r in rows.values() if batch == "all" or batch == r["batch"]]
    chosen = list(dict.fromkeys(ids or SAMPLES))
    unknown = [str(i) for i in chosen if i not in rows]
    if unknown:
        raise ValueError("不在课设名单中的图号 " + ", ".join(unknown))
    return [rows[i] for i in chosen]


def source_for(stack, source, kind):
    name = TYPES[kind][0]
    zipfile = source / (name + "_trainvaltest.zip")
    if zipfile.is_file():
        return stack.enter_context(ZipFile(zipfile))
    # 兼容解压至同名子目录的情况。
    for parent in (source, source / zipfile.stem):
        if (parent / name).is_dir():
            return parent
    extra = "。若只需原图，可加 --images-only" if kind == "label" else ""
    raise ValueError(f"在 --source 下找不到 {zipfile.name} 或解压后的 {name} 目录{extra}。")


def read_png(src, path, kind, row):
    size = int(row[kind + "_bytes"])
    expected = int(row[kind + "_crc32"], 16)
    if not 0 < size <= 64 * 1024**2:
        raise ValueError("名单中的图像大小异常。")
    if isinstance(src, ZipFile):
        try:
            entry = src.getinfo(path)
        except KeyError as e:
            raise ValueError(f"ZIP 内缺少 {path}") from e
        if (entry.file_size, entry.CRC) != (size, expected):
            raise ValueError(f"ZIP 内文件与课设记录不同，请核对官方原包。文件 {path}")
        raw = src.read(entry)
    else:
        with (src / path).open("rb") as f:
            raw = f.read(size + 1)
    # CRC32 用于发现损坏或重新编码，尺寸与位深用于识别误用的类别图。
    if (len(raw), crc32(raw)) != (size, expected):
        raise ValueError(f"大小或 CRC32 不符，请保留原始 PNG。文件 {path}")
    header = b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", 2048, 1024)
    if not raw.startswith(header) or (kind == "label" and raw[24:26] != b"\x10\x00"):
        raise ValueError(f"PNG 尺寸或实例标注位深不符。文件 {path}")
    return raw


def prepare(args):
    rows = select(args.batch, args.ids)
    kinds = ("image",) if args.images_only else ("image", "label")
    dest = args.out.expanduser().resolve()
    plans = []
    for row in rows:
        stem, split = row["stem"], row["split"]
        city = stem.split("_")[0]
        for kind in kinds:
            folder, suffix, subdir = TYPES[kind]
            rel = f"{folder}/{split}/{city}/{stem}_{suffix}.png"
            out = dest / row["batch"] / subdir / f"{int(row['id'])}.png"
            if not args.check_only and not out.resolve().is_relative_to(dest):
                raise ValueError("目标路径超出输出目录。")
            plans.append((row, kind, rel, out))
    with ExitStack() as stack:
        sources = {k: source_for(stack, args.source.expanduser(), k) for k in kinds}
        if not args.check_only:
            dest.mkdir(parents=True, exist_ok=True)
            needed = sum(int(row[k + "_bytes"]) for row, k, _, out in plans if not out.exists())
            if shutil.disk_usage(dest).free < needed + 8 * 1024**2:
                raise OSError(f"可用空间不足，本次需约 {needed / 1024**2:.1f} MiB。")
        saved = kept = 0
        for row, k, rel, out in plans:
            raw = read_png(sources[k], rel, k, row)
            if args.check_only:
                continue
            if out.exists():
                if out.stat().st_size != len(raw) or out.read_bytes() != raw:
                    raise ValueError(f"已有文件不同，已拒绝覆盖。请用 --out 另存。文件 {out}")
                kept += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as f:
                f.write(raw)
            saved += 1
    for name in BATCHES:
        ids = [r["id"] for r in rows if r["batch"] == name]
        if ids:
            print(f"{name}  {len(ids)} 张" + ("  " + " ".join(ids) if len(ids) <= 12 else ""))
    if args.check_only:
        print(f"已核对源文件 {len(plans)} 份，没有写入数据。")
    else:
        print(f"写入 {saved} 份，已有相同文件 {kept} 份。输出目录 {dest}")
        print("推理只选对应批次的 images 子目录，目录可能保留之前提取的图。")
        if not args.images_only:
            print("labels 为同号原始 16 位实例 ID 图。26000 至 26999 为独立汽车，26 为群体。")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="省略 --ids 和 --batch 时提取 1084、1116、1167、9001、9013。")
    parser.add_argument("--source", required=True, type=Path, help="两份官方 ZIP 或 leftImg8bit、gtFine 文件夹所在目录")
    parser.add_argument("--out", type=Path, default=ROOT / "local_data", help="默认写入脚本旁的 local_data，保留已有文件")
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument("--ids", type=int, nargs="+", metavar="ID", help="按图号选择，例如 --ids 1167 9001")
    choose.add_argument("--batch", choices=(*BATCHES, "all"), help="提取一整批，all 表示六批，按批次分开保存")
    parser.add_argument("--images-only", action="store_true", help="只需左目照片，无需 gtFine")
    parser.add_argument("--check-only", action="store_true", help="读取源文件并逐个验证，不写出文件")
    try:
        prepare(parser.parse_args())
    except (OSError, ValueError, KeyError, BadZipFile, RuntimeError, csv.Error) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
