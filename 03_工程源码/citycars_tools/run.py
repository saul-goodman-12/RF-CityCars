# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Optional single-image accelerated RGB demo and post-experiment checks. Use run_course.py for training."""
import argparse
import datetime as dt
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
for key in ("HF_HUB_OFFLINE","HF_HUB_DISABLE_TELEMETRY","NO_ALBUMENTATIONS_UPDATE","PYTHONDONTWRITEBYTECODE"):
    os.environ[key]="1"
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="4" if key!="OPENBLAS_NUM_THREADS" else "1"


def demonstrate(image):
    """Run the identical set of detector queries and save two aligned visualizations."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from citycars_refine.demo import paint
    from citycars_refine.data import dataset
    from citycars_refine.plans import RUN, fresh, sha, write
    from citycars_tools.speed import setup,source
    from citycars_tools.fast import adjust_rgb
    if image is None:
        folder,doc=dataset("valid")
        image=folder/next(x["file_name"] for x in doc["images"] if x["id"]==610)
    detector,head,tag=setup()
    with Image.open(image) as f:
        rgb=ImageOps.exif_transpose(f).convert("RGB")
    if rgb.width*rgb.height>4_194_304:
        rgb.thumbnail((2048,1536),Image.Resampling.LANCZOS)
    array=np.asarray(rgb)
    with torch.inference_mode():
        pred=detector.raw(rgb)
        points=torch.where((pred["labels"]==0)&(pred["scores"].float()>=.4))[0].tolist()
        before=paint(array,pred,points)
        original={k:pred[k].clone() for k in ("boxes","scores","labels")}
        count=adjust_rgb(pred,array,head,"rgb")
        if any(not torch.equal(pred[k],v) for k,v in original.items()):
            raise ValueError("Detection output changed")
        after=paint(array,pred,points)
    out=fresh("fast_demo_"+dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    Image.fromarray(before).save(out/"before.png")
    Image.fromarray(after).save(out/"after.png")
    write(out/"demo.json",{"source":image.name,"sha256":sha(image),"detector":detector.digest,
                           "refiner":sha(RUN/tag/"head.pt"),"displayed":len(points),"refined":count,
                           "display_threshold":.4,"code":source(),"tag":tag,"lock":sha(RUN/"lock.json"),
                           "output":{k:sha(out/k) for k in ("before.png","after.png")}})
    print(f"Displayed {len(points)} cars. Refined {count} candidate masks.")
    print("Open before.png and after.png in",out)
    print("Output images are examples. Consult final/results.json for the scored population.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",nargs="?",default="demo",choices=("demo","test","groups","benchmark","audit"))
    p.add_argument("--image",type=Path,help="Optional custom RGB image for demo")
    a=p.parse_args()
    if a.stage=="test":
        from citycars_refine.run_course import execute
        execute("-m","unittest","discover","-s","citycars_tools","-t",".")
    elif a.stage=="demo":
        demonstrate(a.image)
    else:
        from citycars_refine.plans import RUN,read,sha
        path={"benchmark":"timing_compact/result.json","groups":"complement/results.json",
              "audit":"compact_check/proof.json"}[a.stage]
        if (RUN/path).exists():
            record=read(RUN/path)
            if record["lock"]!=sha(RUN/"lock.json"):
                raise RuntimeError("Saved output belongs to a different model")
            if a.stage=="groups":
                if record["code"]!=sha(Path(__file__).with_name("groups.py")):
                    raise RuntimeError("Supplemental analysis code changed")
            else:
                from citycars_tools.speed import source
                if record["code"]!=source():
                    raise RuntimeError("Deployment code changed")
            print("Existing verified record. No measurements overwritten.",RUN/path)
            print(record)
        elif a.stage=="groups":
            from citycars_tools.groups import evaluate_complement
            evaluate_complement()
        elif a.stage=="benchmark":
            from citycars_tools.speed import benchmark
            benchmark("timing_compact")
        else:
            from citycars_tools.speed import audit
            audit("compact_check")


if __name__=="__main__":
    main()
