# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Cityscapes course experiment. Local extensions, December 2026.
"""Post-hoc diagnostics on pair transitions and the complementary image group. No model selection."""
import csv
import json
import statistics as stats
from pathlib import Path

from citycars_refine.plans import RUN, fresh, read, sha, write


def split_by_pairs(rows: list[dict], ids: list[int]) -> dict:
    """Keep every frame once, even if there is no labelled car."""
    if [r["image_id"] for r in rows]!=ids or len(set(ids))!=len(ids):
        raise ValueError("Changed image order or duplicate ID")
    return {"adjacent":[r["image_id"] for r in rows if r["pairs"]],
            "other":[r["image_id"] for r in rows if not r["pairs"]]}


def transitions(rows: list[dict], name: str) -> dict:
    """Count all same-pair improvements and regressions at the frozen operating point."""
    keys=set()
    gained=lost=neither=0
    diffs=[]
    for row in rows:
        key=(row["image_id"],*sorted(row["gt"]))
        if key in keys or len(key)!=3 or key[1]==key[2]:
            raise ValueError("Duplicate pair or unexpected key")
        keys.add(key)
        a,b=[row["arms"][s] for s in ("B",name)]
        for cell in (a,b):
            if (cell["count"] not in (0,1,2) or (cell["count"]==2)!=(cell["error"] is not None)
                    or cell["error"] is not None and not 0<=cell["error"]<=1):
                raise ValueError("Conditional error is defined only on fully matched pairs")
        if a["count"]==b["count"]==2:
            diffs.append(b["error"]-a["error"])
        elif a["count"]==2:
            lost+=1
        elif b["count"]==2:
            gained+=1
        else:
            neither+=1
    return {"pairs":len(keys),"common":len(diffs),"gained":gained,"lost":lost,"neither_complete":neither,
            "improved":sum(v<0 for v in diffs),"worse":sum(v>0 for v in diffs),"unchanged":diffs.count(0),
            "mean_delta":stats.fmean(diffs) if diffs else None,"median_delta":stats.median(diffs) if diffs else None}


def evaluate_complement() -> dict:
    """Evaluate the images with no eligible pair, separately from the locked primary comparison."""
    import cv2
    from citycars_lab.metrics import prepare, evaluate
    from citycars_refine.comparisons import paired_ap
    from citycars_refine.data import cache_rows, dataset
    from citycars_refine.lock import verify
    cv2.setNumThreads(1)
    plan=verify()
    name=plan["primary"].split("-")[0]
    source=RUN/"final"
    report=read(source/"results.json")
    if sha(source/"results.json")!=read(source/"checks.json")["results_sha256"]:
        raise ValueError("Report changed after verification")
    _,doc=dataset("confirm")
    adjacent=read(source/"adjacency.json")
    ids=split_by_pairs(adjacent,[x["id"] for x in doc["images"]])
    rows=[json.loads(s) for s in (source/"pairs.jsonl").read_text(encoding="utf8").splitlines()]
    detail=transitions(rows,name)
    pair=report["pairs"][plan["primary"]]
    if (len(rows)!=pair["pairs"] or detail["common"]!=pair["common"]
            or any(pair["models"][k]["both"]!=detail["common"]+detail[stat] for k,stat in [("B","lost"),(name,"gained")])
            or abs(detail["mean_delta"]-pair["error"]["estimate"])>1e-12):
        raise ValueError("Inconsistent pair transition table")
    # Each subset is an image-level subset. Include its crowd regions and negative images.
    keep=set(ids["other"])
    gt=prepare({**doc,"images":[i for i in doc["images"] if i["id"] in keep],
                "annotations":[a for a in doc["annotations"] if a["image_id"] in keep]})
    blocks={"mask":{},"boundary":{}}
    values={}
    for lab in ("B",name):
        batch=cache_rows(RUN/plan["label_to_cache"][lab],"confirm",doc)
        pred=[p for line in batch if line["image_id"] in keep for p in line["predictions"]]
        values[lab]={}
        for kind in blocks:
            score,blocks[kind][lab]=evaluate(gt,pred,kind,{"other":ids["other"]})
            values[lab][kind]=score["other"]
    intervals={k:paired_ap(v,ids["other"],1000)[plan["primary"]] for k,v in blocks.items()}
    summary={"note":"Descriptive, added after seeing primary results. Not an independent confirmation.",
             "primary":plan["primary"],"transitions":detail,"other":values,"intervals":intervals,
             "code":sha(Path(__file__)),"pairs_sha256":sha(source/"pairs.jsonl"),"lock":sha(RUN/"lock.json")}
    dest=fresh("complement")
    with (dest/"transitions.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["image_id","id_1","id_2","pixels","B_count",name+"_count","B_error_pct",
                         name+"_error_pct",name+"_minus_B_pp"])
        for row in rows:
            a,b=[row["arms"][k] for k in ("B",name)]
            writer.writerow([row["image_id"],*row["gt"],row["pixels"],a["count"],b["count"],
                             *[100*t["error"] if t["error"] is not None else "" for t in (a,b)],
                             100*(b["error"]-a["error"]) if a["count"]==b["count"]==2 else ""])
    write(dest/"results.json",summary)
    print(detail,intervals)
    return summary


if __name__=="__main__":
    evaluate_complement()
