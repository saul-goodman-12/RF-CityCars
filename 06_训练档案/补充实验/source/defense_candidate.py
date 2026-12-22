"""Post-hoc diagnostic. Run on CPU with pycocotools, SciPy and NumPy.

Usage: python -B defense_candidate.py --repo ./03_工程源码 --out audit.json
No model or photo is loaded. No tuning, no new AP, and no change to recorded predictions.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import hashlib
import statistics as stats
import numpy as np
from pycocotools import mask as mu
from scipy.optimize import linear_sum_assignment


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def checked(p, expected):
    if digest(p) != expected:
        raise ValueError(f"Unexpected file contents for {p}")


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def rle(item):
    m = item["segmentation"]
    return mu.frPyObjects(m, *m["size"]) if isinstance(m["counts"], list) else m


def overlaps(d, g, crowd=False):
    if not d or not g:
        return np.zeros((len(d), len(g)), dtype=float)
    return mu.iou(d, g, [int(crowd)] * len(g))


def assignments(iou, scores):
    # Reproduce citycars_refine.roi.assign including the secondary score term.
    if min(iou.shape) == 0:
        return {}
    ok = iou >= .30
    value = ok * (iou + .5 * np.asarray(scores)[:, None] + 2. * min(iou.shape) + 1.)
    ii, jj = linear_sum_assignment(value, maximize=True)
    return {int(i): int(j) for i, j in zip(ii, jj) if ok[i, j]}


def summary(data):
    if not data:
        return {"n": 0}
    x, y = np.array(data).T
    d = y - x
    inc, dec, tied = int(sum(d > 0)), int(sum(d < 0)), int(sum(d == 0))
    assert inc + dec + tied == len(data)
    z = dict(n=len(data), improved=inc, worsened=dec, equal=tied,
             mean_iou_before=float(x.mean()), mean_iou_after=float(y.mean()),
             mean_delta=float(d.mean()), median_delta=float(np.median(d)),
             up_cross_50=int(sum((x < .5) & (y >= .5))),
             down_cross_50=int(sum((x >= .5) & (y < .5))),
             gain_at_least_005=int(sum(d >= .05)), loss_at_least_005=int(sum(d <= -.05)))
    return z


def run(repo):
    base = repo / "runs" / "citycars_1218"
    path = base / "confirm" / "_annotations.coco.json"
    expected = read(base/"final"/"checks.json")
    checked(base/"final"/"results.json",expected["results_sha256"])
    report = read(base/"final"/"results.json")
    checked(path,report["annotations_sha256"])
    checked(repo/"citycars_refine"/"roi.py",read(base/"RGB42"/"head.json")["code"]["roi.py"])
    paths = [base / (k + "_confirm") / "predictions.jsonl" for k in ("B", "RGB42")]
    for k, p in zip(("B", "RGB42"),paths):
        checked(p,report["metadata"][k]["predictions_sha256"])
    gt = read(path)
    annotations = defaultdict(list)
    for ann in gt["annotations"]:
        annotations[ann["image_id"]].append(ann)
    totals = dict(frames=0, instances=0, crowds=0, predictions=0, eligible=0,
                  changed=0, skipped_changed=0, matched=0, unmatched=0)
    # The matching describes the training sample rule after the fact. It never decides which masks are refined.
    groups = defaultdict(list)
    exclusions = defaultdict(int)
    worst = []
    by_image = []
    unmatched_zero = defaultdict(int)
    for pic, original, refined in zip(gt["images"],rows(paths[0]),rows(paths[1]),strict=True):
        iid = pic["id"]
        assert original["image_id"] == refined["image_id"] == iid
        objs = [rle(a) for a in annotations[iid] if not a["iscrowd"]]
        ids = [a["id"] for a in annotations[iid] if not a["iscrowd"]]
        crowds = [rle(a) for a in annotations[iid] if a["iscrowd"]]
        totals["frames"] += 1
        totals["instances"] += len(objs)
        totals["crowds"] += len(crowds)
        eligible, a, b, scores = [], [], [], []
        for i, (p,q) in enumerate(zip(original["predictions"],refined["predictions"],strict=True)):
            assert all(p[t] == q[t] for t in ("image_id", "category_id", "bbox", "score"))
            totals["predictions"] += 1
            m = rle(p)
            n = rle(q)
            changed = m != n
            if p["score"] < .20 or int(mu.area(m)) < 9 or min(mu.toBbox(m)[2:]) < 3:
                totals["skipped_changed"] += int(changed)
                continue
            eligible.append(i)
            a.append(m)
            b.append(n)
            scores.append(p["score"])
            totals["changed"] += int(changed)
        totals["eligible"] += len(a)
        before = overlaps(a, objs)
        fixed = assignments(before, scores)
        assert len(set(fixed.values())) == len(fixed)
        after = overlaps(b, objs)
        crowd_ioa = overlaps(a, crowds, True).max(axis=1,initial=0.)
        totals["matched"] += len(fixed)
        totals["unmatched"] += len(a) - len(fixed)
        same = []
        for i in range(len(a)):
            if i in fixed:
                j = fixed[i]
                x, y = float(before[i,j]), float(after[i,j])
                pair = (x,y)
                groups["matched"].append(pair)
                groups["matched_030_to_below_050" if x < .50 else "matched_050_or_higher"].append(pair)
                if x >= .90:
                    groups["matched_090_or_higher_subset"].append(pair)
                if crowd_ioa[i] >= .5:
                    groups["matched_also_overlaps_crowd_subset"].append(pair)
                same.append(pair)
                worst.append(dict(image_id=iid, candidate_index=eligible[i], gt_id=ids[j],
                                  before=x,after=y,delta=y-x))
            else:
                # Do not assign a fake target to compute a change for unmatched predictions.
                best = float(before[i].max(initial=0.))
                if crowd_ioa[i] >= .5:
                    label="crowd_ioa_at_least_050"
                elif best >= .30:
                    label="competing_candidate_best_iou_at_least_030"
                elif best > 0:
                    label="weak_overlap_0_to_below_030"
                else:
                    label="zero_overlap_individual"
                    unmatched_zero["changed"] += int(a[i]!=b[i])
                    unmatched_zero["has_any_overlap_after"] += int(after[i].max(initial=0.)>0.)
                    unmatched_zero["best_iou_at_least_050_after"] += int(after[i].max(initial=0.)>=.5)
                exclusions[label] += 1
        by_image.append(dict(image_id=iid,n=len(same),delta_sum=sum(y-x for x,y in same)))
    assert totals["frames"] == 300 and totals["instances"] == 2770 and totals["predictions"] == 27170
    assert totals["eligible"] == report["metadata"]["RGB42"]["refined"] == 4524
    assert totals["skipped_changed"] == 0 and totals["unmatched"] == sum(exclusions.values())
    assert totals["matched"] + totals["unmatched"] == totals["eligible"]
    assert totals["matched"] == sum(len(groups[k]) for k in ("matched_030_to_below_050","matched_050_or_higher"))
    # Paired resampling by complete image, retaining all original matched candidates per sampled image.
    rng = np.random.default_rng(1218)
    sampling = rng.integers(0,len(by_image), size=(1000,len(by_image)))
    n = np.asarray([row["n"] for row in by_image])[sampling].sum(1)
    d = np.asarray([row["delta_sum"] for row in by_image])[sampling].sum(1)
    assert min(n)>0
    sorted_delta=sorted(worst,key=lambda a:a["delta"])
    return dict(scope="Post-hoc descriptive check on 300 confirmation images. Conditional on original B42 predictions. Not AP or recall.",
                source_hashes=dict(B=report["metadata"]["B"]["predictions_sha256"], RGB42=report["metadata"]["RGB42"]["predictions_sha256"], gt=report["annotations_sha256"]),
                rules=[
                    "Use B42 score >= 0.20, own mask area >= 9 and both mask dimensions >= 3. Other predictions remain unchanged.",
                    "Match eligible original masks 1-to-1 to non-crowd masks using roi.assign and IoU >= 0.30. Keep that same GT for RGB42 comparison.",
                    "Matched groups use assigned baseline IoU, not best post-refinement overlap. Children suffixed subset are nested.",
                    "Unassigned masks have no target and do not contribute to mean or win/loss. They are candidate counts, not missed vehicles or false positives.",
                    "For descriptive breakdown of unassigned only, prioritize a crowd region covering >= half the original mask. Otherwise use best original IoU with any independent car.",
                    "Bootstrap draws 1000 sets of 300 images with replacement, seed 1218. Conditional on fixed weights, group choices and the 300-frame sample. Correlated frames can narrow this interval."
                ],totals=totals, matched_stats={k:summary(v) for k,v in groups.items()},
                matched_mean_delta_image_bootstrap_95=np.quantile(d/n,[.025,.975]).tolist(),
                unmatched_breakdown=dict(exclusions),zero_independent_overlap_detail=dict(unmatched_zero),
                largest_drops=sorted_delta[:3],largest_gains=sorted_delta[-3:][::-1])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path("./03_工程源码"))
    p.add_argument("--out",type=Path,default=Path(__file__).with_suffix(".json"))
    opt=p.parse_args()
    report=run(opt.repo)
    text=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    opt.out.write_text(text,encoding="utf8")
    print(text)
