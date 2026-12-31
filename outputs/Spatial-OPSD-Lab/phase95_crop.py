"""Exploratory C vs F. Teacher-only central grid, student always sees the original canvas."""
from pathlib import Path
import random
import time
import torch
from transformers import GenerationConfig
from phase95_data import ROOT,SEEDS,training,read,sha,require,question
from phase95_train import lock
from phase95_eval import prepare
from phase92_train import prior
from phase9_report import csv_text
from phase9_route import (PLAN,SOURCE,load_base,attach_adapters,adapter_parameters,
                          fingerprint,sample,optimize_batch,checkpoint,save_json,build_inputs,
                          set_adapter_mode,reload_adapter,predict)


def fit(seed,out,model,proc,adapters,params,data,manifest):
    out.mkdir(exist_ok=True)
    require(not (out/"adapter.safetensors").exists(),"Unverified F")
    initial=fingerprint(params)
    require(initial==read(prior(seed)/"plan.json")["initial"],seed)
    opt=torch.optim.AdamW(params.values(),lr=PLAN["lr"],weight_decay=0)
    order=list(range(120))
    random.Random(int(seed)).shuffle(order)
    history=[]
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step,i in enumerate(order,1):
        items=data[2*i:2*i+2]
        batch=sample(model,proc,adapters,items)
        rec=manifest["rows"][i]
        cropped=rec["size"]==5 and not rec["outer"]
        if cropped:
            prompt=question(3,rec["moves"],True)
            for j,(r,img) in enumerate(items):
                require("gold" not in r and img.size==(560,560),"Unlabeled full student image")
                s,_,ids,log=batch[j]
                teacher=build_inputs(proc,model.device,img.crop((112,112,448,448)),prompt)
                batch[j]=(s,teacher,ids,log)
        loss,norm,n,current=optimize_batch(batch,model,adapters,params,opt,())
        if step==1:
            anchor=current
        history.append(dict(step=step,pair=i,loss=loss,scale=1.,cropped=cropped,grad_norm=norm,tokens=n,
                            rollouts=[x[3] for x in batch]))
        del batch
        if step==1 or step%30==0:
            print("F",seed,step,round(loss,4),round(time.monotonic()-t,1),flush=True)
            save_json(out/"steps.json",history)
    drift=checkpoint(out/"adapter.safetensors",model,adapters,params,anchor)
    require({int(x["step"].item()) for x in opt.state.values()}=={120},"AdamW")
    save_json(out/"train.json",dict(arm="F",seed=seed,initial=initial,weights=fingerprint(params),drift=drift,
              steps=sha(out/"steps.json"),protocol=sha(ROOT/"crop.json"),gate=None,
              seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()/2**30))


@torch.inference_mode()
def evaluate(seed,out,jobs,model,proc,adapters):
    t=time.monotonic()
    path=ROOT/("scores-F-"+seed+".csv")
    meta=path.with_suffix(".json")
    if meta.exists():
        require(read(meta)["csv"]==sha(path),"Modified scores")
        return
    reload_adapter(adapters,out/"adapter.safetensors")
    weight=fingerprint(adapter_parameters(adapters))
    require(weight==read(out/"train.json")["weights"],"F weights")
    set_adapter_mode(adapters,True)
    cfg=GenerationConfig(do_sample=False,max_new_tokens=6,eos_token_id=model.generation_config.eos_token_id,
                         pad_token_id=model.generation_config.pad_token_id)
    rows=[]
    for j in range(0,len(jobs),8):
        part=jobs[j:j+8]
        predictions=predict(model,proc,cfg,[(img,q) for _,img,q in part])
        rows.extend(dict(id=uid,raw=ans) for (uid,_,_),ans in zip(part,predictions,strict=True))
    content=csv_text(rows).encode("utf-8")
    require(not path.exists() or path.read_bytes()==content,"Changed F scores")
    path.write_bytes(content)
    save_json(meta,dict(csv=sha(path),test=sha(ROOT/"test.json"),weights=weight,
                        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()/2**30))
    print(seed,"F evaluated",flush=True)


def run():
    lock(ROOT/"crop.json",dict(script=sha(Path(__file__)),exploratory=True,protocol=sha(ROOT/"protocol.json"),
         test=sha(ROOT/"test.json"),diagnostic=sha(ROOT/"diagnostic.json"),
         change="C with teacher-only center 3 by 3 and remapped coordinates on 30 inner pairs",
         primary="F minus C; inner and outer following rates; same evaluation after diagnosis"))
    groups,manifest=training()
    require(read(ROOT/"train-split.json")==manifest,"Training data")
    jobs=prepare()
    model,proc=load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side="left"
    for j,seed in enumerate(SEEDS):
        torch.manual_seed(int(seed))
        if j==0:
            adapters=attach_adapters(model,**PLAN["lora"])
            params=adapter_parameters(adapters)
        else:
            with torch.no_grad():
                for layer in adapters.values():
                    torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
                    layer.lora_B.zero_()
        out=ROOT/("F-"+seed)
        if not (out/"train.json").exists():
            fit(seed,out,model,proc,adapters,params,groups["C"],manifest)
        evaluate(seed,out,jobs,model,proc,adapters)


if __name__=="__main__":
    run()
