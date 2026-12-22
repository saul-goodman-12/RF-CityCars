"""按原有划分规则从本地官方 ZIP 目录恢复 fresh 名单，只读取 ZIP 元数据，不训练、不推理。
不保存文件名清单、图片或真值。先前试跑只用了压缩包前段，因此也重建它的入选集合。
"""
from pathlib import Path
from hashlib import sha256
import argparse
import struct
import zipfile


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def seq(name):
    return name.rsplit("_", 2)[0]


def digest(names):
    return sha256("\n".join(names).encode()).hexdigest()


def entries(path, folder, suffix, prefix):
    pool, partial, ids = {}, set(), {}
    with zipfile.ZipFile(path) as z, path.open("rb") as raw:
        for item in z.infolist():
            if not item.filename.endswith(suffix):
                continue
            train = folder + "/train/" in item.filename
            val = folder + "/val/" in item.filename
            if not (train or val):
                continue
            label = Path(item.filename).name[:-len(suffix)]
            ids[label] = (item.file_size, item.CRC)
            if train:
                pool[label] = item.filename
                if item.header_offset < prefix:
                    raw.seek(item.header_offset + 26)
                    fn, extra = struct.unpack("<HH", raw.read(4))
                    if item.header_offset + 30 + fn + extra + item.compress_size <= prefix:
                        partial.add(label)
    require(len(pool) == 2975, "ZIP 目录不匹配，请使用原版 Cityscapes trainvaltest。")
    return pool, partial, ids


def recover(archives):
    f = "_leftImg8bit.png"
    photos, p1, ids = entries(archives/"leftImg8bit_trainvaltest.zip", "leftImg8bit", f, 314214827)
    marks, p2, _ = entries(archives/"gtFine_trainvaltest.zip", "gtFine", "_gtFine_instanceIds.png", 40902849)
    require(set(photos) == set(marks) and len(p1 & p2) == 137, "原始 ZIP 顺序或前段试跑目录发生变化。")
    def pick(names, n, m):
        s = sorted(names, key=lambda k: sha256(("42/train/" + k.lower()).encode()).digest())
        return set(s[:n] + s[-m:])
    used = pick(photos, 600, 100) | pick(p1 & p2, 32, 8) | (set(ids) - set(photos))
    require(len(used) == 1215, "早期划分重建失败")
    stages = [
        ("defense-rf-v1/", 160, "765877c4d307f3da63932c4f5e6d69a054504ac4a542c12d67a7db70d8c7f08f"),
        ("mechanism-v1/", 240, "70f9d9de8e8972d21f2f9d5f0a605061a7f0680f5c66f3e1a1835088aca96b69"),
        ("rf-trainsize-confirm-v1/", 240, "8eff0f0b423af31ee35e8b1a4b132e94384c938ea5d1de87d31da79db73d5078"),
    ]
    for prefix, count, expected in stages:
        blocked = {seq(k+f) for k in used}
        same = {ids[k] for k in used} if prefix == stages[-1][0] else set()
        candidates = {}
        for k in sorted(photos, key=lambda x: sha256((prefix+x+f).encode()).digest()):
            if seq(k+f) not in blocked and ids[k] not in same:
                candidates.setdefault(seq(k+f), k)
        selection = list(candidates.values())[:count]
        names = [k+f for k in selection]
        require(len(names) == count and digest(names) == expected, "划分摘要不符，停止于 " + prefix)
        used.update(selection)
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="官方两个 ZIP 的目录")
    paths = recover(parser.parse_args().archives)
    print("fresh", len(paths), "images", len(set(map(seq,paths))), "sequences")
    print("ordered names SHA-256", digest(paths))
