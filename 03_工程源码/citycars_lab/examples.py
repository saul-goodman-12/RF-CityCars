"""Local experimental overlays. The code archive never contains the source images.

The development example is selected only by GT geometry. The held-out examples
are marked as extremes on common matches. All quantitative rows are kept.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .geometry import disk, pairs
from .integrity import read
from .pair_metrics import group_by_image
from .protocol import DATA, DIR, sha256
from .subsets import annotations, decode, gt_small


def annuli(masks: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Independent CPU visualization of the two weighting rules on GT masks."""
    all_bands,dilates=[],[]
    for m in masks:
        a=np.ascontiguousarray(m,dtype=np.uint8)
        erosion=cv2.erode(a,disk(2),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        all_bands.append(cv2.dilate(a,disk(2))-erosion)
        dilates.append(cv2.dilate(a,disk(4)))
    ring=np.stack(all_bands).astype(bool)
    hits=np.stack(dilates).astype(np.int32)
    return ring,ring & ((hits.sum(0)-hits)>0)


def choose_examples(rows: list[dict]) -> dict:
    """Select largest signed local error changes, zone>=32 grid pixels, common pairs only."""
    eligible=[r for r in rows if r["common"] and r["pixels"]>=32]
    if not eligible:
        return {}

    def delta(r: dict) -> float:
        return r["arms"]["D"]["error"]-r["arms"]["C"]["error"]

    out={}
    best,worst=min(eligible,key=delta),max(eligible,key=delta)
    if delta(best)<0:
        out["lower"]=best
    if delta(worst)>0:
        out["higher"]=worst
    if not out:
        out["equal"]=eligible[0]
    return out


def crop_window(box: list[int]) -> tuple[int,int,int,int]:
    """Fit a landscape viewport to both cars, clipped to the 2048 by 1024 scene."""
    a,b,w,h=map(int,box)
    H=min(1024,max(180,int(np.ceil(1.3*h)),int(np.ceil(w*1.25*9/16))))
    W=min(2048,max(w,round(H*16/9)))
    x=min(2048-W,max(0,a+(w-W)//2))
    y=min(1024-H,max(0,b+(h-H)//2))
    return x,y,W,H


def _crop(scene: np.ndarray, box: tuple[int,int,int,int]) -> np.ndarray:
    x,y,w,h=box
    return scene[y:y+h,x:x+w].copy()


def _save(path: Path, scene: np.ndarray) -> None:
    image=Image.fromarray(scene)
    image.thumbnail((900,540),Image.Resampling.LANCZOS)
    image.save(path)


def _blend(rgb: np.ndarray, flags: np.ndarray, col: tuple, opacity: float) -> None:
    idx=flags.astype(bool)
    rgb[idx]=np.rint((1-opacity)*rgb[idx]+opacity*np.array(col)).astype(np.uint8)


def render_masks(scene: np.ndarray, gt: np.ndarray, est: np.ndarray) -> np.ndarray:
    """Two matched instances have fixed colors. White lines trace GT, pink means overlap."""
    rgb=(scene*.77).astype(np.uint8)
    for mask,col in zip(est,[(5,220,232),(255,146,26)]):
        _blend(rgb,mask,col,.56)
        edge=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        _blend(rgb,edge,col,.96)
    _blend(rgb,est[0]&est[1],(252,49,136),.94)
    for target in gt:
        boundary=target-cv2.erode(target,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        _blend(rgb,boundary,(255,255,255),.96)
    return rgb


def dev_example(out: Path) -> None:
    """Illustrate C and D for one substantial pair selected by GT, without using predictions."""
    doc,lookup=annotations("valid")
    options=[]
    for im in doc["images"]:
        obs=[a for a in lookup[im["id"]] if not a["iscrowd"]]
        if len(obs)<2:
            continue
        m=gt_small(obs)
        for (i,j),zone in pairs(m).items():
            z=int(zone.sum())
            area=min(obs[i]["area"],obs[j]["area"])
            if area<3000 or z<40:
                continue
            # Prefer two large visible objects that share a long facing band.
            rank=z*area**.3
            options.append((rank,im["id"],i,j,z,im["file_name"]))
    _,iid,i,j,pixels,name=max(options)
    obs=[a for a in lookup[iid] if not a["iscrowd"]]
    grid=gt_small(obs)
    rings,contact=annuli(grid)
    with Image.open(DATA/"valid"/name) as source:
        native=np.array(source.convert("RGB"))
    objects=np.stack([decode(obs[i]),decode(obs[j])])
    box=crop_window(cv2.boundingRect(objects[0]|objects[1]))
    img=_crop(native,box)
    crop_gt=np.stack([_crop(o,box) for o in objects])
    _save(out/"bands_GT.png",render_masks(img,crop_gt,crop_gt))
    result={"split":"valid","image_id":iid,"gt":[obs[i]["id"],obs[j]["id"]],"file":name,
            "crop":box,"zone_pixels":pixels,"selection":"largest facing pixels times smaller area^0.3"}
    for tag,band in (("C",rings),("D",contact)):
        rgb=(img*.65).astype(np.uint8)
        for o,col in zip(crop_gt,((5,220,232),(255,146,26))):
            _blend(rgb,o,col,.36)
        highlight=(band[i]|band[j]).astype(np.uint8)
        large=cv2.resize(highlight,(2048,1024),interpolation=cv2.INTER_NEAREST_EXACT)
        _blend(rgb,_crop(large,box),(255,241,61),.9)
        _save(out/f"bands_{tag}.png",rgb)
        result[tag+"_union_pixels"]=int(highlight.sum())
    (out/"bands.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("GT illustration",iid,pixels,result["C_union_pixels"],result["D_union_pixels"])


def render_pair(out: Path, label: str, row: dict, lookup: dict, files: dict, predictions: dict) -> dict:
    """Render the same two car identities in all methods. Errors come from the frozen grid."""
    iid=row["image_id"]
    obs={a["id"]:a for a in lookup[iid]}
    truth=np.stack([decode(obs[k]) for k in row["gt"]])
    box=crop_window(cv2.boundingRect(truth[0]|truth[1]))
    with Image.open(DATA/"test"/files[iid]) as source:
        scene=_crop(np.array(source.convert("RGB")),box)
    cropped=np.stack([_crop(a,box) for a in truth])
    _save(out/f"{label}_GT.png",render_masks(scene,cropped,cropped))
    for arm in ("B","C","D"):
        indices=row["arms"][arm]["pred_idx"]
        estimates=np.stack([_crop(decode(predictions[arm][iid][j]),box) for j in indices])
        _save(out/f"{label}_{arm}.png",render_masks(scene,cropped,estimates))
    return {**row,"file":files[iid],"crop":box}


def cases(out: Path, results: Path) -> None:
    """Create opposing examples from the same quantitative evaluation."""
    scored=read(results/"results.json")
    if scored["preview"] or scored["split"]!="test":
        raise ValueError("Need completed, frozen test scores")
    with (results/"pairs.jsonl").open(encoding="utf-8") as fp:
        rows=[json.loads(l) for l in fp]
    if len(rows)!=scored["pair_summary"]["pairs"]:
        raise ValueError("Incomplete diagnostics")
    chosen=choose_examples(rows)
    doc,lookup=annotations("test")
    files={im["id"]:im["file_name"] for im in doc["images"]}
    predictions={}
    for arm in ("B","C","D"):
        path=DIR/scored["cache"]/(arm+".jsonl")
        if sha256(path)!=scored["prediction_hashes"][arm]:
            raise ValueError("Unexpected prediction file")
        with path.open(encoding="utf-8") as stream:
            predictions[arm]=group_by_image([p for line in stream for p in json.loads(line)["predictions"]])
    info={k:render_pair(out,k,r,lookup,files,predictions) for k,r in chosen.items()}
    (out/"cases.json").write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf-8")
    print("Contrasting examples",{k:r["image_id"] for k,r in info.items()})


def main() -> None:
    """Generate GT or held-out figures locally. No web requests."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test",action="store_true")
    args=p.parse_args()
    cv2.setNumThreads(1)
    out=DIR/"figures"
    out.mkdir(exist_ok=True)
    if args.test:
        cases(out,DIR/"results_frozen_test")
    else:
        dev_example(out)


if __name__=="__main__":
    main()

