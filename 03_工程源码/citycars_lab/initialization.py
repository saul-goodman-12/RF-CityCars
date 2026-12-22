"""Reproduce the class-index diagnosis without training or accessing any test images."""
import gc
import json

import pytorch_lightning as pl
import torch
from rfdetr.training import RFDETRDataModule, build_trainer

from .models import MAIN, RUNS, make_module, model_digest, verify_transfer
from .run import KEY, config, data_check, write_json

ALLOWED = ("class_embed.weight","class_embed.bias","transformer.enc_out_class_embed.0.weight",
           "transformer.enc_out_class_embed.0.bias")


def affected_rows(before: dict, after: dict) -> list[str]:
    """Reject any change beyond the four expected output-zero slices."""
    if before.keys()!=after.keys():
        raise ValueError("State keys changed")
    keys=[k for k,v in before.items() if not torch.equal(v,after[k])]
    if set(keys)!=set(ALLOWED) or any(not torch.equal(before[k][1:],after[k][1:]) for k in keys):
        raise ValueError("The comparison should change exactly the four output-zero slices")
    return sorted(keys)


def main() -> None:
    """Validate default and corrected one-class initializations against the same development data."""
    data_check(MAIN)
    folder=RUNS/"initialization"
    folder.mkdir(parents=True,exist_ok=False)
    result={"source":"official COCO car index 3 to local index 0","split":"valid","fit_steps":0}
    before=None
    for init in ("legacy","car"):
        out=folder/init
        out.mkdir()
        pl.seed_everything(42,workers=True)
        cfg=config(MAIN,out,20,2,1e-5,42)
        module=make_module(cfg,init)
        now={k:v.detach().cpu().clone() for k,v in module.model.state_dict().items()}
        if init=="legacy":
            before=now
        else:
            verify_transfer(module)
            result["changed_tensors"]=affected_rows(before,now)
            del before
        dg=model_digest(module.model)
        trainer=build_trainer(cfg,module.model_config,accelerator="gpu",devices=[0],
                              include_training_callbacks=False,enable_progress_bar=False,enable_model_summary=False)
        dm=RFDETRDataModule(module.model_config,cfg)
        vals=trainer.validate(module,datamodule=dm,verbose=False)
        dev={k:float(v) for k,v in vals[0].items() if k.startswith("val/")}
        if KEY not in dev or model_digest(module.model)!=dg:
            raise ValueError("Unexpected validation result or mutation")
        result[init]={"digest":dg,"metrics":dev}
        write_json(out/"val.json",dev)
        del dm,trainer,module,now
        gc.collect()
        torch.cuda.empty_cache()
    write_json(folder/"comparison.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

