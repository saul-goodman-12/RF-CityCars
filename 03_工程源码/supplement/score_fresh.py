"""复核报告的四个 fresh 条件。默认只还原名单。只在显式选择 --predictions 或 --fit672 后评分。
--predictions 路径只读存档预测，--fit672 通过本地主工程的 B42、RGB42 与指定的 672 权重推理。
这份课设交接入口整合原 pipelines，绝不会触发训练。读取模型文件时请使用可信来源。
"""
from pathlib import Path
from collections import defaultdict
import argparse
import gzip
import io
import json
import os
import sys
import zipfile

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path[:0] = [str(HOME), str(ROOT), str(ROOT/"src")]
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", NO_ALBUMENTATIONS_UPDATE="1")
from rebuild_split import recover, require, digest

KEYS = ("T384_672", "T672_672", "T672_672R", "T672_864")


def cached(path, names):
    out = defaultdict(list)
    for slot, name in enumerate(names):
        for tag in ("T384","T672"):
            fn = path/tag/f"{slot:03d}.json.gz"
            with gzip.open(fn, "rt", encoding="utf-8") as f:
                d = json.load(f)
            require(d["iid"] == 9001+slot and d["filename"] == name, "批次或图片顺序不符")
            for k in KEYS:
                if k.split("_")[0] == tag:
                    out[k].extend(d["rows"][k])
    return out


def predict(archives, names, fit672):
    import torch
    import numpy as np
    import cv2
    from PIL import Image
    from citycars_refine.predict import Detector
    from citycars_refine.train_head import load_head
    from citycars_refine.plans import RUN, sha, read
    from citycars_lab.predict import serialize
    from citycars_tools.fast import adjust_rgb
    from rfdetr.datasets.coco import make_coco_transforms_square_div_64
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "需要支持 BF16 的 CUDA 环境")
    require(sha(fit672/"best.pt") == read(fit672/"best.json")["sha256"], "672 权重摘要不符")
    cfg = read(fit672/"training_config.json")["model_config"]
    require(cfg["resolution"] == 672 and cfg["positional_encoding_size"] == 32, "672 配置不符")
    require(read(fit672/"run_summary.json")["completed"], "672 训练记录尚未完成")
    torch.cuda.set_per_process_memory_fraction(.45,0)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark=False
    out=defaultdict(list)
    with torch.inference_mode(), zipfile.ZipFile(archives/"leftImg8bit_trainvaltest.zip") as z:
        image_paths = {Path(x).name:x for x in z.namelist() if "leftImg8bit/train/" in x and x.endswith(".png")}
        model = Detector("B42")
        head, info = load_head(RUN/"RGB42",torch.device("cuda"))
        require(info["mode"]=="rgb" and info["seed"]==42,"RGB42 配置不符")
        transforms = {n:make_coco_transforms_square_div_64("val",n,scale_jitter=False) for n in (672,864)}
        print("B42, RGB42, fit672 SHA-256",model.digest,info["best_sha256"],sha(fit672/"best.pt"))
        for tag in ("T384","T672"):
            if tag == "T672":
                state=torch.load(fit672/"best.pt", map_location="cpu", weights_only=True, mmap=True)
                model.module.model.load_state_dict(state,strict=True)
                model.module.eval()
                del state
            for slot, name in enumerate(names):
                with Image.open(io.BytesIO(z.read(image_paths[name]))) as im:
                    pic = im.convert("RGB")
                for side in ((672,) if tag=="T384" else (672,864)):
                    model.transform=transforms[side]
                    raw=model.raw(pic)
                    key=tag+"_"+str(side)
                    out[key].extend(serialize(raw,9001+slot,0,(1024,2048)))
                    if key=="T672_672":
                        adjust_rgb(raw,np.asarray(pic),head,"rgb")
                        out[key+"R"].extend(serialize(raw,9001+slot,0,(1024,2048)))
                    del raw
    return out


def labels(archives,names):
    from PIL import Image
    import numpy as np
    from pycocotools import mask as mu
    images,gt=[],[]
    with zipfile.ZipFile(archives/"gtFine_trainvaltest.zip") as z:
        lookup={Path(n).name:n for n in z.namelist() if "gtFine/train/" in n and n.endswith("_gtFine_instanceIds.png")}
        for slot, name in enumerate(names):
            iid=9001+slot
            images.append(dict(id=iid,height=1024,width=2048,file_name=name))
            key=name.replace("_leftImg8bit.png","_gtFine_instanceIds.png")
            with Image.open(io.BytesIO(z.read(lookup[key]))) as im:
                inst=np.array(im,dtype=np.int32)
            require(inst.shape==(1024,2048),"标注分辨率不符")
            for k in np.flatnonzero(np.bincount(inst.reshape(-1))):
                if k!=26 and k//1000!=26:
                    continue
                rle=mu.encode(np.asfortranarray(inst==k,dtype=np.uint8))
                gt.append(dict(id=len(gt)+1,image_id=iid,category_id=1,segmentation=rle,iscrowd=int(k==26),
                               area=int(mu.area(rle)),bbox=mu.toBbox(rle).tolist()))
    require(len(images)==240 and sum(not a["iscrowd"] for a in gt)==2214 and len(gt)==2295,"真值不匹配")
    return dict(images=images,annotations=gt,categories=[dict(id=1,name="car")],info={})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--predictions",type=Path,help="历史 local/pred/fresh 目录（只使用缓存）")
    mode.add_argument("--fit672",type=Path,help="已完成的 fit672 目录（将使用 GPU 推理）")
    args=parser.parse_args()
    names=recover(args.archives)
    print("fresh",len(names),digest(names),flush=True)
    if args.predictions is None and args.fit672 is None:
        print("仅核对名单，未推理或评分。")
        return
    from citycars_lab.metrics import evaluate
    records=cached(args.predictions,names) if args.predictions is not None else predict(args.archives,names,args.fit672)
    for x,y in zip(records["T672_672"],records["T672_672R"],strict=True):
        require(all(x[k]==y[k] for k in ("image_id","category_id","score","bbox")), "细化前后的框或分数不同")
    truth=labels(args.archives,names)
    groups={"all":[x["id"] for x in truth["images"]]}
    out={}
    for key in KEYS:
        require(len(records[key]) and set(x["image_id"] for x in records[key])<=set(groups["all"]), "预测集异常")
        mask,_=evaluate(truth,records[key],"mask",groups)
        box,_=evaluate(truth,records[key],"box",groups)
        out[key]=100*mask["all"]["AP"]
        print(key, "predictions",len(records[key]),"Mask AP",out[key],"Box AP",100*box["all"]["AP"],flush=True)
    for left,right in ((1,0),(2,1),(2,3)):
        print(KEYS[left],"-",KEYS[right],"=",out[KEYS[left]]-out[KEYS[right]],"Mask AP points")
    print("只输出当前评分，不会改写归档的实验结果。")


if __name__=="__main__":
    main()
