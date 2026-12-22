# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Independent deployment check. Run after the locked report is complete. Never trains or selects weights."""
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from citycars_lab.predict import serialize
from citycars_refine.benchmark import summarize
from citycars_refine.data import cache_rows, dataset
from citycars_refine.lock import verify
from citycars_refine.native import adjust
from citycars_refine.plans import RUN, fresh, read, sha, write
from citycars_refine.predict import Detector
from citycars_refine.train_head import load_head
from .fast import adjust_rgb

HERE=Path(__file__).resolve().parent


def setup():
    """Bind the deployment path to the original selected base and RGB weights."""
    plan=verify()
    tag=plan["primary"].split("-")[0]
    head,info=load_head(RUN/tag,torch.device("cuda"))
    detector=Detector("B42")
    if (detector.digest!=info["train"]["weights_sha256"] or info["mode"]!="rgb"
            or info["best_sha256"]!=plan["weights"][tag]):
        raise ValueError("Expected the original verified RGB winner")
    cv2.setNumThreads(1)
    return detector,head,tag


def source():
    return {p.name:sha(p) for p in (HERE/"speed.py",HERE/"fast.py")}


@torch.inference_mode()
def compare(detector,head,tag,split="valid",limit=None):
    """Check every serialized prediction for both arms on the same RGB images, including all small masks."""
    if split not in ("valid","confirm"):
        raise ValueError("Expected valid or confirm")
    folder,doc=dataset(split)
    if split=="confirm":
        report=read(RUN/"final"/"results.json")
        for lab in ("B",tag):
            if sha(RUN/f"{lab}_{split}"/"predictions.jsonl")!=report["metadata"][lab]["predictions_sha256"]:
                raise ValueError("Locked predictions have changed")
    cache={lab:cache_rows(RUN/f"{lab}_{split}",split,doc) for lab in ("B",tag)}
    count,chosen,done=0,0,0
    for i,im in enumerate(doc["images"][:limit]):
        with Image.open(folder/im["file_name"]) as f:
            rgb=f.convert("RGB")
        result=detector.raw(rgb)
        if serialize(result,im["id"],0,(rgb.height,rgb.width))!=cache["B"][i]["predictions"]:
            raise ValueError(f"Baseline differs on {im['id']}")
        chosen+=adjust_rgb(result,np.asarray(rgb),head,"rgb")
        current=serialize(result,im["id"],0,(rgb.height,rgb.width))
        if current!=cache[tag][i]["predictions"]:
            raise ValueError(f"RGB differs on {im['id']}")
        count+=len(current)
        done+=1
        del result
        if done%25==0:print("Exact serialized predictions",split,done,count,flush=True)
    return {"frames":done,"car_candidates":count,"refined":chosen,"exact_matches":True,
            "prediction_sha256":{k:sha(RUN/f"{k}_{split}"/"predictions.jsonl") for k in ("B",tag)}}


@torch.inference_mode()
def measure(detector,head,n=50,repeats=3):
    """Compare the same in-memory decoded images with synchronized timings in rotating order."""
    folder,doc=dataset("valid")
    methods={"B":None,"RGB_reference":adjust,"RGB_compact":adjust_rgb}
    rows=[]
    keys=list(methods)
    for j in range(repeats):
        for i,im in enumerate(doc["images"][:n]):
            with Image.open(folder/im["file_name"]) as f:
                rgb=f.convert("RGB")
            shift=(i+j)%len(keys)
            order=keys[shift:]+keys[:shift]
            if i%2:order=order[::-1]
            claims=[]
            for name in order:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                result=detector.raw(rgb)
                fn=methods[name]
                amount=fn(result,np.asarray(rgb),head,"rgb") if fn else 0
                torch.cuda.synchronize()
                elapsed=(time.perf_counter()-start)*1000
                if fn: claims.append(amount)
                rows.append({"rep":j+1,"image_id":im["id"],"name":name,"ms":elapsed,"refined":amount,
                             "peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20})
                del result
            if len(set(claims))!=1:raise ValueError("Unequal crop counts")
        print("Balanced timing pass",j+1,"complete",flush=True)
    return rows,summarize(rows,keys)


def benchmark(dest):
    """Write a separate paired measurement. Do not alter the locked timing or test results."""
    if not (RUN/"timing"/"result.json").exists():
        raise RuntimeError("Run the reference benchmark first.")
    detector,head,tag=setup()
    out=fresh(dest)
    proof=compare(detector,head,tag,"valid")
    rows,table=measure(detector,head)
    with (out/"times.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    proof.update({"tag":tag,"lock":sha(RUN/"lock.json"),"gpu":torch.cuda.get_device_name(),
                  "timings":table,"times_sha256":sha(out/"times.csv"),"code":source(),
                  "scope":"50 decoded validation frames x 3 repetitions, synchronized batch-1 inference to GPU "
                          "native masks. Balanced method order. Identical image IDs and selected crop counts. "
                          "No disk I/O, visualization or metric serialization in timed regions."})
    write(out/"result.json",proof)
    print(table,flush=True)


def audit(dest):
    """Check full predictions after choosing a deployment implementation on development timings."""
    timing=read(RUN/"timing_compact"/"result.json")
    if timing["code"]!=source():raise ValueError("Benchmark the exact sources before the independent check")
    detector,head,tag=setup()
    result=compare(detector,head,tag,"confirm")
    result.update({"code":source(),"lock":sha(RUN/"lock.json"),"tag":tag})
    out=fresh(dest)
    write(out/"proof.json",result)
    print(result,flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("preview","benchmark","audit"))
    a=p.parse_args()
    if a.stage=="preview":
        detector,head,tag=setup()
        print(compare(detector,head,tag,"valid",6))
        print(measure(detector,head,n=16,repeats=1)[1])
    elif a.stage=="benchmark":
        benchmark("timing_compact")
    else:
        audit("compact_check")
