"""Read-only checks of archived aggregates. Requires Python 3.10+ standard library only."""
from pathlib import Path
import ast
import csv
from collections import defaultdict
import hashlib
import json
import math
from statistics import median, mean

HERE = Path(__file__).resolve().parent

def load(f):
    return json.loads((HERE/f).read_text(encoding="utf-8-sig"))

def table(f):
    with (HERE/f).open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))

def require(valid, reason):
    if not valid:
        raise ValueError(reason)

def equal(a,b,tolerance=1.e-7):
    require(abs(float(a)-float(b)) <= tolerance, f"{a} vs {b}")

def percentile(v,p):
    w=sorted(v)
    t=p*(len(w)-1)
    i=math.floor(t)
    return w[i]+(w[math.ceil(t)]-w[i])*(t-i)

def inventory():
    entries=table("manifest.csv")
    require(len(entries)==len({r["file"] for r in entries}),"duplicate path")
    for r in entries:
        p=(HERE/r["file"]).resolve()
        require(p.is_relative_to(HERE),"path outside archive")
        b=p.read_bytes()
        require(int(r["bytes"])==len(b),r["file"])
        require(hashlib.sha256(b).hexdigest()==r["sha256"],r["file"])
        if p.suffix==".py":
            ast.parse(b.decode("utf-8-sig"))
        if p.suffix==".json":
            load(r["file"])
    print("Archive integrity and Python syntax:",len(entries),"files")

def times(f,method,frame,repeat,n,methods,summary=None):
    rec=table(f)
    require(len(rec)==n*repeat*methods,f)
    groups=defaultdict(lambda:defaultdict(list))
    for r in rec:
        groups[r[method]][int(r[frame])].append(r)
    require(len(groups)==methods,f)
    complete=set(next(iter(groups.values())))
    result={}
    for k,byframe in groups.items():
        require(len(byframe)==n and set(byframe)==complete,f)
        for i,items in byframe.items():
            require(len(items)==repeat,f)
            if "position" in items[0]:
                require(len({r["position"] for r in items})==repeat,f)
            crop="count" if "count" in items[0] else "refined"
            require(len({v[crop] for v in items})==1,f)
        ms=[float(r["ms"]) for g in byframe.values() for r in g]
        result[k]={i:median(float(x["ms"]) for x in seq) for i,seq in byframe.items()}
        if summary is not None:
            equal(summary[k]["median_ms"],median(ms))
            equal(summary[k]["p95_ms"],percentile(ms,.95))
    return result

def early():
    p=load("dev100/class_initialization.json")
    require(p["fit_steps"]==0 and len(p["changed_tensors"])==4,"initialization")
    d=table("dev100/resampling_dev.csv")
    for k,s in load("dev100/resampling_dev.json").items():
        points=[x for x in d if x["grid"]==k]
        require(len(points)==s["cars"]==871,"scale")
        equal(sum(int(x["empty"]) for x in points),s["vanished"])
        equal(median(float(x["mask_iou"]) for x in points),s["mask_median"])
    a=load("dev100/pilot/pilot_eval.json")
    for line in table("dev100/pilot/scores.csv"):
        v=a["models"][line["model"]][line["scope"]][line["kind"]]
        equal(line["AP_pts"],100*v["AP"],1.e-6)
    s=table("dev100/pilot/coverage_E.csv")
    require(len(s)==3 and sum(int(x["zero_before"]) for x in s)==17479,"E coverage")
    require(all(int(x["zero_after"])==0 for x in s),"E sampling")
    times("dev100/speed/timing.csv","name","image_id",3,50,2,load("dev100/speed/timing.json")["timings"])
    v=times("dev100/speed/timing_compact.csv","name","image_id",3,50,3)
    grid=times("dev100/grid/timings.csv","name","image_id",3,50,8)
    require(len(grid)==8,"grid")
    timing=HERE.parents[1]/"01_实验复核/records/dev100/timing50.json"
    if timing.exists():
        recorded=json.loads(timing.read_text(encoding="utf-8-sig"))
        raw=table("dev100/speed/timing_compact.csv")
        for k in v:
            m=[float(r["ms"]) for r in raw if r["name"]==k]
            equal(median(m),recorded["timings"][k]["median_ms"])
            equal(percentile(m,.95),recorded["timings"][k]["p95_ms"])
    print("Development: resampling, sampling pilot and timing records OK")

def supplement():
    info=load("extra160/scope.json")
    plan=load("extra160/plan.json")
    require(len(set(plan["files"]))==info["n"]==160,"160 filenames")
    scores={r["arm"]:r for r in table("extra160/summary.csv")}
    counts=table("extra160/crop_counts.csv")
    require(len(counts)==160 and max(int(r["Top3"]) for r in counts)<=3,"160 counts")
    for key in ("RGB384","Top3","RGB672"):
        equal(sum(int(r[key]) for r in counts), scores[key]["refined"])
    for r in table("extra160/all_AP.csv"):
        key=(r["kind"],r["scope"])
        if key in [("mask","all"),("box","all"),("boundary","adjacent")]:
            equal(scores[r["model"]][r["kind"]],r["AP_pts"],1e-6)
    for k,arm in load("extra160/intervals.json").items():
        for label,stats in arm.items():
            a,b=label.split("-")
            equal(100*stats["estimate"],float(scores[a][k])-float(scores[b][k]))
            require(stats["draws"]==1000 and stats["interval"][0]<=stats["interval"][1],label)
    t=times("extra160/timing.csv","method","image_id",6,48,6,scores)
    ds=[t["RGB384"][i]-t["B672"][i] for i in t["B672"]]
    print("160 images: directly using 672 was faster on",sum(d>0 for d in ds),"/ 48 frames")

def deployment():
    loc="prior240/deploy/"
    scores={r["model"]:r for r in table(loc+"deployment.csv")}
    for r in table(loc+"deployment_paired.csv"):
        k="mask" if r["kind"]=="mask" else "adj_boundary"
        equal(float(scores[r["left"]][k])-float(scores[r["right"]][k]),r["difference"])
    stats={r["method"]:r for r in table(loc+"time_summary.csv")}
    t=times(loc+"timing.csv","method","frame",8,32,8,stats)
    for r in table(loc+"time_comparisons.csv"):
        ds=[t[r["candidate"]][i]-t[r["reference"]][i] for i in t[r["reference"]]]
        equal(median(ds),r["median_of_paired_differences"])
        equal(sum(d<0 for d in ds),r["faster"])
    other=times(loc+"cost_followup.csv","method","frame",4,208,4)
    z={int(r["frame"]):int(r["count"]) for r in table(loc+"cost_followup.csv") if r["method"]=="RGB384"}
    require(not set(t["B384"]).intersection(z),"timing samples overlap")
    bands=load(loc+"cost_followup.json")["bands"]
    for key,b in bands.items():
        ids=[i for i,q in z.items() if min(24,q//8*8)==int(key)]
        d=[other["RGB384"][i]-other["B672"][i] for i in ids]
        equal(len(d),b["n"])
        equal(sum(x<0 for x in d),b["rgb_faster"])
        equal(median(d),b["median"]["contrast"])
    mac=sum(int(row["macs"]) for row in table(loc+"conv_layers.csv"))
    equal(mac,load(loc+"conv_work.json")["conv_macs_per_crop"])
    print("Prior 240: 32 + 208 distinct timed frames and deployment deltas OK")

def regions():
    for group,n in [("main300",1212),("prior240",1148)]:
        loc=group+"/regions/"
        for name,summary in [("sectors.csv","locality.json"),("sectors_native.csv","native.json")]:
            g=table(loc+name)
            if name=="sectors.csv":
                equal(len(g),n)
            for r in g:
                equal(float(r["near_gain"])-float(r["other_gain"]),r["excess"])
            avg=100*mean(float(r["excess"]) for r in g)
            if summary=="locality.json" and group=="main300":
                equal(avg,-1.4764691636623495,1e-5)
            else:
                x=load(loc+summary)["within_car"]
                equal(len(g),x["n"])
                equal(avg,x["mean_pct"]["excess"],1e-5)
            print(group,name,len(g),"within-car excess in pp",round(avg,4))
    for e in table("main300/pair_examples.csv"):
        for k in ("B","RGB42"):
            equal(100*int(e["wrong_"+k])/int(e["checks"]),e["error_"+k+"_pct"])
    a=table("prior240/analysis/ablations_audit.csv")
    require(len(a)==240 and all(r["all_predictions"]==r["production_agreement"] for r in a),"head replay")
    g=table("prior240/transfer/guard_audit.csv")
    require(len(g)==240 and sum(int(r["noncar_changed"]) for r in g)==0,"COCO guard")

def resolution():
    p="prior240/resolution/prior_"
    data=table(p+"draws.csv")
    scores={r["label"]:r for r in table(p+"scores.csv")}
    require(len(data)==1000 and len(scores)==11,"prior study")
    for r in table(p+"paired.csv"):
        channel=r["metric"]
        key="boundary_adj" if channel=="boundary" else channel
        x,y=r["candidate"],r["reference"]
        equal(float(scores[x][key])-float(scores[y][key]),r["delta"])
        s=[float(o[x+"__"+channel])-float(o[y+"__"+channel]) for o in data]
        equal(percentile(s,.025),r["low"])
        equal(percentile(s,.975),r["high"])
    print("Prior 240: 1,000 stored image resamples, paired percentile intervals OK")

if __name__=="__main__":
    inventory()
    early()
    supplement()
    deployment()
    regions()
    resolution()
    print("OK. Recalculated from archived tables only. No inference or training.")
