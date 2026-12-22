"""Shared, auditable source of numerical values for the local report and slideshow."""
import csv
import json
from pathlib import Path
from statistics import median

from .integrity import KEY, audit, read
from .protocol import DATA, DIR, LOCK, MODES, sha256

BOX = "val/mAP_50_95"
LABELS={"A":"COCO 直接推理","Z":"单类未训练","B":"原始损失","C":"整圈边界","D":"相邻边界"}


def percentages(data: dict) -> dict:
    """Convert AP, precision, recall and F1 fractions for display. Leave counts untouched."""
    fields=("AP","AP50","AP75","precision","recall","F1")
    return {k:round(100*v,8) if k in fields else v for k,v in data.items()}


def curve(rows: list[dict]) -> dict:
    """Extract development scores in points and the aggregate training point hit rate."""
    points=sum(h.get("sampled_points",0) for h in rows)
    hits=sum(h.get("weighted_points",0) for h in rows)
    elapsed=[h["elapsed_s"] for h in rows]
    return {"mask":[round(h[KEY]*100,8) for h in rows],"box":[round(h[BOX]*100,8) for h in rows],
            "hits":hits,"points":points,"fraction":hits/points if points else None,
            "median_s":round(median(t-t0 for t,t0 in zip(elapsed,[0]+elapsed)),1)}


def conclusion(effect: dict) -> str:
    """Restrict claims to the fixed model comparison and image sampling interval."""
    lo,hi=effect["interval"]
    if lo<=0<=hi:
        return "配对区间覆盖零，现有证据不足以判断相邻加权优于整圈加权。"
    if lo>0:
        return "在这批图像和本次训练下，相邻加权的边界 AP 较高。仍需换种子验证。"
    return "在这批图像和本次训练下，相邻加权的边界 AP 较低。仍需换种子验证。"


def recheck(name: str) -> dict:
    """Compare the chosen development epoch to the strict checkpoint reload."""
    d=DIR/name
    best=read(d/"best.json")
    check=DIR/("replay_"+name)
    summary=read(check/"run_summary.json")
    if not summary["completed"] or summary["reload_sha256"]!=best["sha256"]:
        raise ValueError("Reloaded a different checkpoint")
    val=read(check/"val.json")
    diffs={k:abs(v-val[k]) for k,v in best.items() if k.startswith("val/")}
    return {"box":val[BOX],"mask":val[KEY],"max_gap":max(diffs.values()),
            "n_metrics":len(diffs),"epoch":best["epoch"]}


def read_history(d: Path) -> list:
    """Read the epoch snapshots in the order they were produced."""
    return [json.loads(line) for line in (d/"history.jsonl").read_text(encoding="utf-8").splitlines()]


def scale_stats() -> dict:
    """Supplement the unscored resolution diagnostic with an IoU=.75 cut."""
    summary=read(DIR/"resampling_dev.json")
    with (DIR/"resampling_dev.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    for k,r in summary.items():
        subset=[x for x in rows if x["grid"]==k]
        if len(subset)!=r["cars"]:
            raise ValueError("Resampling count mismatch")
        r.update(mask75=sum(float(x["mask_iou"])>=.75 for x in subset),
                 boundary75=sum(float(x["overlap"])>=.75 for x in subset))
    return summary


def collect() -> dict:
    """Read verified records, without running or changing any model."""
    report=audit()
    training={}
    for arm in MODES:
        d=DIR/arm
        stats=report["arms"][arm]
        replay=recheck(arm)
        loss=[]
        with (d/"metrics.csv").open(encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                if row["train/loss"]:
                    loss.append(float(row["train/loss"]))
        if len(loss)!=20:
            raise ValueError("Expected per-epoch losses")
        series=curve(read_history(d))
        training[arm[0]]={**series,**stats,"loss":loss,"replay":replay}
    scored=read(DIR/"results_frozen_test"/"results.json")
    if scored["protocol_sha256"]!=sha256(LOCK) or scored["split"]!="test" or scored["preview"]:
        raise ValueError("Not the locked test results")
    pairs=scored["pair_summary"]
    if (pairs["pairs"]!=2352 or pairs["pair_images"]!=171
            or any(v["all"]["mask"]["positives"]!=1883 for v in scored["models"].values())):
        raise ValueError("Holdout mismatch")
    models={k:{s:{m:percentages(r) for m,r in types.items()} for s,types in scopes.items()}
            for k,scopes in scored["models"].items()}
    manifest=read(DATA/"manifest.json")
    data={s:{k:v for k,v in a.items() if k!="files"} for s,a in manifest["splits"].items()}
    notes={}
    if (DIR/"zero_01"/"val.json").exists():
        z=read(DIR/"zero_01"/"val.json")
        notes["zero"]={"box":100*z[BOX],"mask":100*z[KEY]}
    for label in ("pilot_low","pilot_fix"):
        if (DIR/label/"history.jsonl").exists():
            notes[label]=curve(read_history(DIR/label))
    return {"models":models,"training":training,"stats":report,"labels":LABELS,"data":data,
            "intervals":scored["intervals"],"pairs":pairs,"bands":read(DIR/"figures"/"bands.json"),
            "cases":read(DIR/"figures"/"cases.json"),"scale":scale_stats(),"development":notes,
            "conclusion":conclusion(scored["intervals"]["boundary_adjacent"]["D-C"])}


if __name__=="__main__":
    record=collect()
    target=DIR/"records.json"
    target.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(record["conclusion"],target)

