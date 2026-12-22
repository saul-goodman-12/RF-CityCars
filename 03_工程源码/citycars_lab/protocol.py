"""Record the planned comparison before beginning any of its three training runs."""
import datetime as dt
import hashlib
import json
from pathlib import Path

LAB = Path(__file__).resolve().parent
ROOT = LAB.parent
DIR = ROOT / "runs" / "citycars_1217"
DATA = ROOT / "data" / "citycars_main"
MODES = {"B42":"base","C42":"all","D42":"near"}
FIT_FILES = ("models.py", "trace.py", "run.py", "boundary.py", "subsets.py", "geometry.py")
LOCK = DIR / "protocol.json"


def sha256(p: Path) -> str:
    """Read a local file in blocks."""
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan() -> dict:
    """Freeze source bytes, evaluation targets and decision rules."""
    return {
        "question": "Does local supervision at facing boundaries improve separation of neighbouring cars?",
        "reference": {"A":"COCO pretrained, car=3", "Z":"single-class corrected initialization, no training"},
        "arms": MODES,
        "initial_sha256":"7fc8861893de842e5f877d7be202936d659a4a62ed16184074513122aa4cac43",
        "source_sha256":{f:sha256(LAB/f) for f in FIT_FILES},
        "manifest_sha256":sha256(DATA/"manifest.json"),
        "gt_sha256":{s:sha256(DATA/s/"_annotations.coco.json") for s in ("train","valid","test")},
        "subset_sha256":{s:sha256(DIR/f"{s}_pairs.json") for s in ("valid","test")},
        "recipe":{"epochs":20,"batch":2,"accumulate":2,"lr":1e-5,"seed":42,"resolution":384,
                  "group_detr":1,"freeze_encoder":True,"ema":False,"test_during_fit":False},
        "reason":"pilot_low kept development mask AP closer to initialization over the early epochs. "
                 "Batch and LR both changed versus pilot_fix. The pilot is not a causal ablation.",
        "selection":"Highest valid/100 mask AP[.50:.95] from epochs 1-20 using the fit callback. Earliest tie. "
                    "The zero-epoch model Z remains a separate reference.",
        "training":"B original loss. C per-instance weighted BCE in a radius-2 ring. D same weighting, "
                   "only on ring points within radius 4 of another noncrowd car. Weight 3 vs 1.",
        "evaluation":"Local 200-image holdout from official val. Native 2048x1024 masks. Single car category. "
                     "RF-DETR top 100 then class filter. COCO .50:.05:.95, 101 recall points, maxDets 100. "
                     "No score cutoff for AP. Boundary overlap=min(mask IoU, inner-strip IoU), crowd as in COCO. "
                     "Strip width round(.005*diagonal)=11, 3x3 erosion. Also report on 171 GT-locked images "
                     "with >=1 adjacent pair, keeping all cars on those images.",
        "primary":"D minus C Boundary AP on the 171-image subset, in percentage points. Check D vs B too.",
        "secondary":"Full and adjacent-image box/mask/boundary AP, AP50 and AP75. Fixed P/R/F1 from COCO "
                    "matches at IoU>=.50 and scores>=.40. No changes based on holdout performance.",
        "pair_check":"2352 unordered GT pairs locked at 384. One-to-one maximum-cardinality mask match at "
                     "score >= .40, IoU >= .50 on native masks, then maximize IoU. Both-found rate over all pairs. "
                     "Compare binary mismatch in both facing regions on exactly the same pairs found by B,C,D. "
                     "Report this conditional comparison alongside missed pairs.",
        "uncertainty":"Paired image bootstrap, 1000 draws with replacement, seed 1217. Percentile 95% intervals. "
                      "One fit seed only. Conditional on these trained models. No claim of general superiority.",
        "display":"Use common pairs, preferably with visible facing regions. Show both improvement and regression. "
                  "Label illustrative selections explicitly. Numerical results include every eligible image."
    }


def verify_plan() -> dict:
    """Abort if the protocol or the recorded training inputs have changed."""
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    if lock["plan"] != plan():
        raise ValueError("Changed protocol, source, GT or adjacency list")
    return lock["plan"]


def main() -> None:
    """Create an exclusive record, or check the existing one."""
    if LOCK.exists():
        verify_plan()
        print("Existing plan verified", sha256(LOCK))
        return
    if any((DIR/name).exists() for name in MODES):
        raise FileExistsError("Protocol must precede the three independent fits")
    data = {"created":dt.datetime.now().astimezone().isoformat(), "plan":plan()}
    with LOCK.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2)
    print("Locked", data["created"],sha256(LOCK))


if __name__ == "__main__":
    main()

