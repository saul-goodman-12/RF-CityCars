"""Development-only resampling sensitivity test, with no detector or predicted scores.

This is a diagnostic reconstruction of GT occupancy. It is neither a
theoretical bound on the network nor a COCO AP calculation.
"""
import csv
import json

import cv2
import numpy as np

from .geometry import boundary
from .subsets import RUNS,annotations,decode


def reconstruct(a: np.ndarray, side: int) -> np.ndarray:
    """Average binary mask occupancy to a square, bilinearly restore it and threshold at >.5."""
    h,w=a.shape
    occ=cv2.resize(a.astype(np.float32),(side,side),interpolation=cv2.INTER_AREA)
    return (cv2.resize(occ,(w,h),interpolation=cv2.INTER_LINEAR)>.5).astype(np.uint8)


def _iou(a: np.ndarray,b: np.ndarray) -> float:
    """Intersection over union for binary masks with nonempty GT."""
    overlap=cv2.countNonZero(cv2.bitwise_and(a,b))
    return overlap/(cv2.countNonZero(a)+cv2.countNonZero(b)-overlap)


def compare(a: np.ndarray,approx: np.ndarray) -> tuple[float,float]:
    """Return region IoU and raw inner-strip IoU."""
    return _iou(a,approx),_iou(boundary(a),boundary(approx))


def main() -> None:
    """Evaluate only independent GT car masks in the development data."""
    cv2.setNumThreads(1)
    doc,_=annotations("valid")
    filename=RUNS/"resampling_dev.json"
    if filename.exists():
        print(filename.read_text(encoding="utf-8"))
        return
    data=[]
    for ann in doc["annotations"]:
        if ann["iscrowd"]:
            continue
        truth=decode(ann)
        for size in (384,96):
            pred=reconstruct(truth,size)
            m,b=compare(truth,pred)
            data.append({"image":ann["image_id"],"annotation":ann["id"],"area":ann["area"],"grid":size,
                         "mask_iou":m,"strip_iou":b,"overlap":min(m,b),"empty":int(cv2.countNonZero(pred)==0)})
    report={}
    for size in (384,96):
        rows=[i for i in data if i["grid"]==size]
        if len(rows)!=871:
            raise ValueError("Invalid development GT")
        report[str(size)]={"cars":len(rows),"vanished":sum(i["empty"] for i in rows),
             "mask_median":float(np.median([r["mask_iou"] for r in rows])),
             "strip_median":float(np.median([r["strip_iou"] for r in rows])),
             "mask_matches":sum(i["mask_iou"]>=.5 for i in rows),
             "boundary_matches":sum(i["overlap"]>=.5 for i in rows),
             "mask_pass_boundary_fail":sum(i["mask_iou"]>=.5 and i["strip_iou"]<.5 for i in rows)}
    with (RUNS/"resampling_dev.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    with filename.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()

