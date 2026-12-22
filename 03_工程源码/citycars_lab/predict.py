"""Predict fixed model arms with RF-DETR postprocessing and cache lossless RLEs.

Formal test runs are guarded by the training audit. The separate CPU preview
uses only the first few development images. It never writes to the test folder.
"""
import argparse
import datetime as dt
from itertools import islice
import json
from pathlib import Path
import time

import cv2
import pytorch_lightning as pl
from rfdetr.training import RFDETRDataModule, RFDETRModelModule
import torch
from torch import Tensor

from .encoding import pack_image
from .integrity import audit, check_coverage, read
from .models import MAIN, RUNS, WEIGHTS, WEIGHT_SHA, make_module, model_digest, sha
from .protocol import LOCK, verify_plan
from .run import config, write_json

ARMS = ("A","Z","B","C","D")


def serialize(result: dict[str, Tensor], iid: int, label: int, size: tuple[int,int]) -> list[dict]:
    """Retain every car in the model top-k. Bound the size of a host-side mask batch."""
    masks = result["masks"]
    labels = result["labels"]
    if (tuple(masks.shape)!=(len(labels),1,*size) or masks.dtype!=torch.bool or len(labels)>100):
        raise ValueError("Expected native bool masks with up to 100 candidates")
    valid = torch.where(labels==label)[0]
    out = []
    for idx in valid.split(16):
        if not len(idx):
            continue
        out.extend(pack_image(iid,label,labels[idx].cpu().numpy(),
                              result["scores"][idx].float().cpu().numpy(),
                              result["boxes"][idx].float().cpu().numpy(),
                              masks[idx,0].cpu().numpy()))
    return out


def load_arm(lab: str, out: Path, plan: dict) -> tuple[RFDETRModelModule,dict]:
    """Load originals and trained weights using distinct initialization paths."""
    cfg = config(MAIN,out,20,2,1e-5,42)
    if lab not in (*ARMS,"pilot"):
        raise ValueError(lab)
    init = {"A":"coco","Z":"car"}.get(lab,"legacy")
    module = make_module(cfg,init)
    source = WEIGHT_SHA
    if init=="legacy":
        folder = RUNS/("pilot_low" if lab=="pilot" else lab+"42")
        file = folder/"best.pt"
        source = sha(file)
        if read(folder/"best.json")["sha256"]!=source:
            raise ValueError("Changed best.pt")
        module.model.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"),strict=True)
    if init=="coco":
        raw = torch.load(WEIGHTS,weights_only=True,map_location="cpu")["model"]
        state = module.model.state_dict()
        for layer in ("class_embed","transformer.enc_out_class_embed.0"):
            for suffix in ("weight","bias"):
                key = layer+"."+suffix
                if not torch.equal(state[key].cpu(),raw[key]):
                    raise ValueError("Unexpected change in COCO classifier")
    digest = model_digest(module.model)
    if lab=="Z" and digest!=plan["initial_sha256"]:
        raise ValueError("Unexpected untrained model")
    return module,{"weights_sha256":source,"model_sha256":digest,"car_label":3 if lab=="A" else 0}


@torch.inference_mode()
def predict_arm(lab: str, out: Path, split: str, ids: list[int], plan: dict, preview: bool) -> None:
    """Score exactly the requested image IDs, stopping on wrong resolution or class mapping."""
    if split=="test" and (preview or lab not in ARMS):
        raise ValueError("Test inference requires the complete formal plan")
    start = time.monotonic()
    device = torch.device("cpu" if preview else "cuda")
    if not preview and not torch.cuda.is_bf16_supported():
        raise RuntimeError("For this protocol use the same CUDA bf16 runtime as the fit")
    dest,meta = out/(lab+".jsonl"),out/(lab+".json")
    contract = {"lab":lab,"split":split,"protocol":sha(LOCK),"preview":preview,
                "backend":"cpu-fp32" if preview else "cuda-bf16",
                "predict_sha256":sha(Path(__file__)), "encoding_sha256":sha(Path(__file__).with_name("encoding.py"))}
    if dest.is_file() and meta.is_file():
        old = read(meta)
        if (all(old.get(key)==v for key,v in contract.items()) and old["image_ids"]==ids
                and old["predictions_sha256"]==sha(dest)):
            print("Already verified",lab)
            return
        raise FileExistsError("Incompatible cache. Use a new name")
    pl.seed_everything(42,workers=True)
    module,details = load_arm(lab,out,plan)
    dm = RFDETRDataModule(module.model_config,module.train_config)
    stage = "validate" if split=="valid" else "test"
    dm.setup(stage)
    loader = dm.val_dataloader() if split=="valid" else dm.test_dataloader()
    module.eval().to(device)
    if not preview:
        torch.cuda.reset_peak_memory_stats()
    done,amount = [],0
    tmp = dest.with_suffix(".partial")
    with tmp.open("w",encoding="utf-8",newline="\n") as stream:
        for batch_idx,batch in enumerate(islice(loader,len(ids)) if preview else loader):
            samples,targets = dm.transfer_batch_to_device(batch,device,0)
            if len(targets)!=1 or tuple(samples.tensors.shape)!=(1,3,384,384):
                raise ValueError("Invalid image batch")
            iid = int(targets[0]["image_id"].item())
            size = tuple(map(int,targets[0]["orig_size"].tolist()))
            if size!=(1024,2048) or iid!=ids[batch_idx]:
                raise ValueError(f"Unexpected source image {iid}, dimensions {size}")
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=not preview):
                result = module.predict_step((samples,targets),batch_idx)[0]
            rows = serialize(result,iid,details["car_label"],size)
            del result
            stream.write(json.dumps({"image_id":iid,"predictions":rows},separators=(",",":"),allow_nan=False)+"\n")
            done.append(iid)
            amount += len(rows)
            if len(done)%25==0:
                print(f"{lab}: {len(done)}/{len(ids)}, car candidates={amount}, seconds={time.monotonic()-start:.1f}",flush=True)
    check_coverage(done,ids)
    tmp.replace(dest)
    summary = {**contract,**details,"image_ids":done,"count":amount,"predictions_sha256":sha(dest),
               "seconds":round(time.monotonic()-start,2),"finished":dt.datetime.now().astimezone().isoformat(),
               "peak_allocated_MiB":0 if preview else round(torch.cuda.max_memory_allocated()/2**20,1)}
    write_json(meta,summary)
    print("Saved",lab,len(done),amount,summary["seconds"],flush=True)


def main() -> None:
    """CPU preview on development examples, or full inference after auditing every arm."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("valid","test"),default="valid")
    parser.add_argument("--name",default="frozen")
    parser.add_argument("--preview",type=int,default=0,help="CPU-only check on N development images")
    args=parser.parse_args()
    if (args.preview<0 or args.preview>100 or (args.preview and args.split!="valid")
            or not args.name.replace("_","").isalnum()):
        parser.error("Invalid preview or output name")
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest" if args.preview else "high")
    plan = verify_plan()
    locked = read(RUNS/f"{args.split}_pairs.json")
    ids = sorted(x["image_id"] for x in locked)
    preview = args.preview>0
    if preview:
        ids,arms = ids[:args.preview],("A","Z","pilot")
        checks = {"scope":"validation only"}
    else:
        checks,arms = audit(),ARMS
    out = RUNS/(("preview_" if preview else "pred_")+args.name+"_"+args.split)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"audit.json").exists() and read(out/"audit.json")!=checks:
        raise ValueError("Audit mismatch")
    write_json(out/"audit.json",checks)
    for lab in arms:
        predict_arm(lab,out,args.split,ids,plan,preview)
        if not preview:
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()

