"""Score the cached raw predictions against untouched COCO annotations, on CPU."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2

from .integrity import audit, check_coverage, read
from .metrics import bootstrap, evaluate, prepare
from .pair_metrics import calculate, summarize
from .protocol import DIR, LAB, LOCK, sha256, verify_plan
from .subsets import annotations


def load_cache(path: Path, meta: dict, ids: list[int]) -> list[dict]:
    """Verify bytes, image coverage, class, per-image limit and total counts."""
    if meta["predictions_sha256"]!=sha256(path) or meta["image_ids"]!=ids:
        raise ValueError("Incorrect cache or image set")
    seen,results = [],[]
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            img=json.loads(line)
            iid = img["image_id"]
            seen.append(iid)
            preds=img["predictions"]
            if len(preds)>100 or any(x["image_id"]!=iid or x["category_id"]!=1 for x in preds):
                raise ValueError("Inconsistent predictions")
            results.extend(preds)
    check_coverage(seen,ids)
    if len(results)!=meta["count"]:
        raise ValueError("Wrong prediction count")
    return results


def write_table(path: Path, models: dict) -> None:
    """Write percentages for reading in Excel. Preserve raw counts."""
    metric=("AP","AP50","AP75","precision","recall","F1")
    with path.open("x",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["arm","scope","images","cars","kind",*[v+"_pct" for v in metric],"TP","FP","FN"])
        for lab,regions in models.items():
            for scope,rows in regions.items():
                for kind,row in rows.items():
                    w.writerow([lab,scope,row["images"],row["positives"],kind,
                                *[round(100*row[v],6) for v in metric],row["TP"],row["FP"],row["FN"]])


def score_all(out: Path, gt: dict, predictions: dict[str,list], locked: list, preview: bool) -> dict:
    """Compute the locked metrics using the same predictions at every threshold."""
    groups={"all": sorted(row["image_id"] for row in locked),
            "adjacent":sorted(row["image_id"] for row in locked if row["pairs"])}
    if not groups["adjacent"]:
        raise ValueError("No adjacent images in evaluation scope")
    model_results={}
    boot={"boundary":{},"mask":{}}
    for lab,items in predictions.items():
        model_results[lab] = {key:{} for key in groups}
        for kind in ("box","mask","boundary"):
            rates,blocks=evaluate(gt,items,kind,groups)
            for name,r in rates.items():
                model_results[lab][name][kind]=r
            if kind in boot and lab in ("B","C","D"):
                boot[kind][lab]=blocks
            print(lab,kind,"all/adjacent AP",*(round(100*rates[s]["AP"],4) for s in groups),flush=True)
    write_table(out/"results.csv",model_results)
    pair_rows=calculate(gt,predictions,locked)
    pair_stats=summarize(pair_rows)
    with (out/"pairs.jsonl").open("x",encoding="utf-8",newline="\n") as f:
        for row in pair_rows:
            f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    print("pairs",len(pair_rows),"common",pair_stats["common_BCD"],flush=True)
    uncertainty={}
    if not preview:
        for kind,scope in [("boundary","adjacent"),("boundary","all"),("mask","all")]:
            uncertainty[kind+"_"+scope]=bootstrap(boot[kind],groups[scope])
            print("Bootstrap",kind,scope,uncertainty[kind+"_"+scope]["D-C"],flush=True)
    return {"models":model_results,"pair_summary":pair_stats,"intervals":uncertainty}


def main() -> None:
    """A result is complete only when results.json has been written."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--name",default="frozen")
    p.add_argument("--tag",default="")
    p.add_argument("--preview",action="store_true")
    args=p.parse_args()
    if (not args.name.replace("_","").isalnum() or (args.tag and not args.tag.isalnum())
            or (args.preview and args.split!="valid")):
        p.error("Invalid name or split")
    start=time.monotonic()
    cv2.setNumThreads(1)
    plan=verify_plan()
    suffix=args.name+"_"+args.split
    cache=DIR/(("preview_" if args.preview else "pred_")+suffix)
    out=DIR/(("check_" if args.preview else "results_")+suffix+("_"+args.tag if args.tag else ""))
    locked=read(DIR/f"{args.split}_pairs.json")
    if args.preview:
        arms=("A","Z","pilot")
        ids=read(cache/"A.json")["image_ids"]
        locked=[row for row in locked if row["image_id"] in ids]
        checks={"scope":"validation only"}
    else:
        arms=("A","Z","B","C","D")
        checks=audit()
    if read(cache/"audit.json")!=checks:
        raise ValueError("Wrong training metadata")
    ids=sorted(row["image_id"] for row in locked)
    meta,preds={},{}
    for lab in arms:
        info=read(cache/(lab+".json"))
        if (info["protocol"]!=sha256(LOCK) or info["split"]!=args.split or info["lab"]!=lab
                or info["preview"]!=args.preview or info["car_label"]!=(3 if lab=="A" else 0)
                or info["encoding_sha256"]!=sha256(LAB/"encoding.py")):
            raise ValueError(f"Wrong predictions: {lab}")
        if not args.preview and (info["predict_sha256"]!=sha256(LAB/"predict.py") or info["backend"]!="cuda-bf16"):
            raise ValueError("Expected common CUDA predictor")
        if lab=="Z" and info["model_sha256"]!=plan["initial_sha256"]:
            raise ValueError("Wrong untrained reference")
        if lab in ("B","C","D") and checks["arms"][lab+"42"]["best_sha256"]!=info["weights_sha256"]:
            raise ValueError("Wrong selected state")
        meta[lab]=info["predictions_sha256"]
        preds[lab]=load_cache(cache/(lab+".jsonl"),info,ids)
    raw,_=annotations(args.split)
    wanted=set(ids)
    raw["images"]=[im for im in raw["images"] if im["id"] in wanted]
    raw["annotations"]=[a for a in raw["annotations"] if a["image_id"] in wanted]
    check_coverage([im["id"] for im in raw["images"]],ids)
    gt=prepare(raw)
    out.mkdir(parents=True,exist_ok=False)
    payload=score_all(out,gt,preds,locked,args.preview)
    payload.update(split=args.split,preview=args.preview,cache=cache.name,prediction_hashes=meta,
                   protocol_sha256=sha256(LOCK),file_sha256={f:sha256(LAB/f) for f in
                   ("encoding.py","geometry.py","metrics.py","pair_metrics.py","score.py","integrity.py")},
                   seconds=round(time.monotonic()-start,2))
    with (out/"results.json").open("x",encoding="utf-8") as stream:
        json.dump(payload,stream,indent=2,allow_nan=False)
    print("Complete",out,payload["seconds"],flush=True)


if __name__=="__main__":
    main()

