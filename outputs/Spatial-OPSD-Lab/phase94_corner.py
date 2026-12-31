"""Exploratory intervention after the main grid evaluation, fixed inner targets."""
from pathlib import Path
import time
import torch
from transformers import GenerationConfig
from phase94_grids import prepare
from phase9_report import csv_text
from phase94_infer import (SOURCE,ROOT,TRAIN,R,SEEDS,load_base,read,sha,require,prior,save_json,
                           attach_adapters,reload_adapter,set_adapter_mode,fingerprint,
                           adapter_parameters,predict)


def experiment():
    jobs,_,_,digest=prepare(ROOT)
    lookup={k:(im,q) for k,im,q in jobs}
    records=[]
    for i in range(40):
        key=f"{i:02d}-5-"
        a,q=lookup[key+"A-short"]
        c,_=lookup[key+"C-outer"]
        for label,img in (("A",a),("C",c)):
            records.append((key+label,img,q))
    spec=dict(source=digest,script=sha(Path(__file__)),batch=8,limit=6,
              test="same two-step prompt and inner answer, exchange the two opposite outer corners",
              diagnostic="follow both outer digits when both differ from the correct inner digit",
              exploratory=True)
    path=ROOT/"corner-plan.json"
    if not path.exists():
        save_json(path,spec)
    require(read(path)==spec,"Plan drift")
    return records


@torch.inference_mode()
def run():
    data=experiment()
    dest=ROOT/"corner.csv"
    require(not dest.exists(),"Already evaluated")
    t=time.monotonic()
    model,proc=load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side="left"
    adapters=attach_adapters(model,**read(TRAIN/"plan.json")["lora"])
    model.requires_grad_(False)
    model.eval()
    cfg=GenerationConfig(do_sample=False,max_new_tokens=6,eos_token_id=model.generation_config.eos_token_id,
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
            for i in range(0,len(data),8):
                part=data[i:i+8]
                pred=predict(model,proc,cfg,[(im,q) for uid,im,q in part])
                for (uid,_,_),ans in zip(part,pred,strict=True):
                    results.append(dict(arm=arm,seed=seed,id=uid,raw=ans,weights=weight))
            print(arm,seed,round(time.monotonic()-t,1),flush=True)
    dest.write_bytes(csv_text(results).encode("utf-8"))
    save_json(ROOT/"corner.json",dict(plan=sha(ROOT/"corner-plan.json"),csv=sha(dest),
              peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-t))


if __name__=="__main__":
    run()
