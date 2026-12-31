"""Additional real-image transfer probe. Use the unchanged Phase 9 horizontal task."""
from pathlib import Path
import time
import torch
from transformers import GenerationConfig
from phase9_data import horizontal
from phase9_report import csv_text
from phase94_infer import (SOURCE,ROOT,TRAIN,R,SEEDS,load_base,read,sha,require,prior,save_json,
                           attach_adapters,reload_adapter,set_adapter_mode,fingerprint,
                           adapter_parameters,predict,csv_rows)


@torch.inference_mode()
def run():
    data=list(horizontal())
    origin=R/"phase9-horizontal-01"
    rows=[r for r in csv_rows(origin/"scores.csv") if r["arm"]=="base"]
    require(sha(origin/"scores.csv")==read(origin/"verified.json")["scores"] and
            all(all(str(v)==ref[k] for k,v in r.items()) for (r,_),ref in zip(data,rows,strict=True)),
            "COCO mismatch")
    ROOT.mkdir(exist_ok=True)
    dest=ROOT/"coco.csv"
    require(not dest.exists(),"Already evaluated")
    t=time.monotonic()
    model,proc=load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side="left"
    adapters=attach_adapters(model,**read(TRAIN/"plan.json")["lora"])
    model.requires_grad_(False)
    model.eval()
    cfg=GenerationConfig(do_sample=False,max_new_tokens=8,eos_token_id=model.generation_config.eos_token_id,
                         pad_token_id=model.generation_config.pad_token_id)
    results=[]
    for arm in ("base","original","mixed","dual"):
        for seed in (SEEDS if arm!="base" else ["-"]):
            weight="base"
            if arm!="base":
                d={"original":prior(seed),"mixed":R/"phase92-01"/seed,"dual":R/"phase93-01"/seed}[arm]
                reload_adapter(adapters,d/"adapter.safetensors")
                weight=fingerprint(adapter_parameters(adapters))
                require(weight==read(d/"train.json")["weights"],arm)
            set_adapter_mode(adapters,arm!="base")
            for i in range(0,len(data),4):
                part=data[i:i+4]
                pred=predict(model,proc,cfg,[(im,r["prompt"]) for r,im in part])
                for (r,_),ans in zip(part,pred,strict=True):
                    results.append(dict(arm=arm,seed=seed,id=r["id"],raw=ans,weights=weight))
            print(arm,seed,round(time.monotonic()-t,1),flush=True)
    dest.write_bytes(csv_text(results).encode("utf-8"))
    save_json(ROOT/"coco.json",dict(script=sha(Path(__file__)),csv=sha(dest),source=sha(origin/"scores.csv"),
              batch=4,limit=8,peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-t))


if __name__=="__main__":
    run()
