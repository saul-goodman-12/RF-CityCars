"""Post-hoc sensitivity analysis only. Re-score existing Cityscapes car predictions on CPU.

Usage in the RF-DETR project environment:
    python -B defense136.py --out new136.json
Requires the original manifest, official-val complement and B/RGB42 caches.
No new fit, inference, parameter selection, or writes to the project.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


def sequence(file):
    match = re.fullmatch(r"([a-z]+_[0-9]{6})_[0-9]{6}_leftImg8bit[.]png", file)
    if not match:
        raise ValueError("Unexpected Cityscapes filename " + file)
    return match[1]


def audit(repo):
    sys.path.insert(0, str(repo))
    import cv2
    from citycars_lab.metrics import prepare, evaluate
    from citycars_refine.score import adjacency
    from citycars_refine.comparisons import paired_ap
    from citycars_refine.data import cache_rows, dataset
    from citycars_refine.plans import RUN, MAIN, LABELS, read, sha

    if RUN.resolve() != (repo/'runs/citycars_1218').resolve():
        raise RuntimeError("Incorrect local package selected")
    cv2.setNumThreads(1)
    manifest = MAIN / "manifest.json"
    parts = read(manifest)["splits"]
    first = {k: parts[k]["files"] for k in ("train", "valid", "test")}
    assert list(map(len, first.values())) == [600, 100, 200]
    folder, doc = dataset("confirm")
    ref = RUN / "final"
    report = read(ref/"results.json")
    assert read(ref/"checks.json")["results_sha256"] == sha(ref/"results.json")
    assert read(RUN/"lock.json")["primary"] == "RGB42-B"
    assert report["annotations_sha256"] == sha(folder/LABELS)
    assert report["adjacency_sha256"] == sha(ref/"adjacency.json")
    obs = {x["id"]: x["file_name"] for x in doc["images"]}
    prior = set().union(*first.values())
    assert len(prior) == 900 and len(obs)==len(set(obs.values()))==300
    assert not prior.intersection(obs.values())
    known = {k:set(map(sequence,names)) for k,names in first.items()}
    excluded = set().union(*known.values())
    keep = sorted(i for i,f in obs.items() if sequence(f) not in excluded)
    old = [i for i in obs if i not in keep]
    assert len(keep)==136 and len(set(sequence(obs[i]) for i in keep))==len(keep)
    locked = read(ref/"adjacency.json")
    links = {x["image_id"]:x["pairs"] for x in locked}
    sub = {"all":keep,"adjacent":[i for i in keep if links[i]]}
    assert len(sub["adjacent"])==110
    gt = prepare({**doc, "images":[x for x in doc["images"] if x["id"] in keep],
                  "annotations":[x for x in doc["annotations"] if x["image_id"] in keep]})
    assert {x["image_id"]:x["pairs"] for x in adjacency(gt)}=={i:links[i] for i in keep}
    metadata = {
        "status":"Post-hoc sensitivity subset of the existing 300 images, not a new independent test.",
        "rule":"Keep a frame iff its city + sequence filename prefix is absent from all prior 600 train, 100 development, and 200 early holdout filenames. The frame ID is excluded from this prefix.",
        "limitation":"All Frankfurt frames dropped. Sequence novelty and city composition cannot be separated. The two remaining cities were also present in the earlier 200. Prefixes may not capture all scene dependence.",
        "units":"AP points (0 to 100), delta = RGB42 minus B, image-paired percentile 95% confidence interval, 1000 resamples, seed 1218. Fixed detector and fixed refiner.",
        "evaluation":"Identical original COCO matching and scoring, up to 100 candidates per image. Boundary AP uses every car on retained frames with at least one annotated adjacent pair.",
        "dev_images_same_sequence_as_train":sum(sequence(f) in known["train"] for f in first["valid"]),
        "confirm_images_with_shared_sequence":{k:sum(sequence(f) in seqs for f in obs.values()) for k,seqs in known.items()},
        "removed_by_city":dict(Counter(obs[i].split('_')[0] for i in old)),
        "kept_by_city":dict(Counter(obs[i].split('_')[0] for i in keep)),
        "n_sequences_kept":len(set(sequence(obs[i]) for i in keep)),
        "n_pairs":sum(len(links[i]) for i in sub["adjacent"]),
        "groups":sub,
        "sha256":{"script":sha(Path(__file__))}
    }
    files = [manifest,folder/LABELS,folder/"proof.json",RUN/"lock.json",ref/"results.json",
             ref/"checks.json",ref/"adjacency.json",repo/"citycars_lab/metrics.py",
             repo/"citycars_refine/score.py",repo/"citycars_refine/comparisons.py"]
    predictions = {}
    fields = ("image_id","category_id","bbox","score")
    fixed = None
    for name in ("B","RGB42"):
        d = RUN/report["folders"][name]
        predfile = d/"predictions.jsonl"
        assert report["metadata"][name]["predictions_sha256"]==sha(predfile)
        rows = cache_rows(d,"confirm",doc)
        chosen = [p for row in rows if row["image_id"] in keep for p in row["predictions"]]
        assert not read(d/"meta.json")["preview"]
        comparison = [tuple(p[k] for k in fields) for p in chosen]
        if fixed is not None:
            assert fixed==comparison
        fixed = comparison
        files += [d/"meta.json",predfile]
        predictions[name] = chosen
    metadata["same_boxes_labels_scores_and_order"]=True
    metadata["candidates_per_arm"]=len(fixed)
    metadata["sha256"].update({p.relative_to(repo).as_posix():sha(p) for p in files})
    results = {}
    for kind,key in (("box","all"),("mask","all"),("boundary","adjacent")):
        entries = {}
        scores = {}
        for name,p in predictions.items():
            stats, entries[name] = evaluate(gt,p,kind,{key:sub[key]})
            group = stats[key]
            scores[name] = 100*group["AP"]
        diff = scores["RGB42"]-scores["B"]
        if kind == "box":
            assert diff == 0
            ci = [0.,0.]
        else:
            sample = paired_ap(entries,sub[key],draws=1000)["RGB42-B"]
            assert abs(diff-100*sample["estimate"])<1e-8
            ci = [v*100 for v in sample["interval"]]
        results[kind+"_"+key]={"images":group["images"],"noncrowd_cars":group["positives"],
                             **scores,"delta":diff,"interval95":ci}
        print(kind,key,results[kind+"_"+key],flush=True)
    return {"metadata":metadata,"scores":results}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out",type=Path,default=Path(__file__).with_suffix(".json"))
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    data=audit(args.repo.resolve())
    with args.out.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
