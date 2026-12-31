"""Phase 9.4 inference only. Each arm is an independent, verifiable checkpoint."""
import argparse
import csv
import time
from pathlib import Path
import torch
from transformers import GenerationConfig
from phase9_infer import SOURCE, predict, count_data
from phase9_route import (read, sha, require, load_base, attach_adapters, reload_adapter,
                          adapter_parameters, fingerprint, set_adapter_mode, save_json)
from phase9_report import R, TRAIN, SEEDS, csv_rows, LAB
from phase92_train import prior

ROOT = R/"phase94-01"


def batches(task):
    if task == "count":
        source = R/"phase9-count-01"
        old = [r for r in csv_rows(source/"scores.csv") if r["arm"]=="base"]
        data = list(count_data())
        require(sha(source/"scores.csv")==read(source/"verified.json")["scores"] and
                all(all(ref[k]==str(v) for k,v in r.items()) for ref,(r,_) in zip(old,data,strict=True)),
                "Different CountBench questions")
        return [(r["id"],im,r["prompt"]) for r,im in data], 8, 4, sha(source/"scores.csv")
    from phase94_grids import prepare
    return prepare(ROOT)


@torch.inference_mode()
def run(task):
    ROOT.mkdir(exist_ok=True)
    jobs,limit,size,digest = batches(task)
    require(len(set(x[0] for x in jobs))==len(jobs)>0,"Job identity")
    arms = ["mixed","dual"] if task=="count" else ["base","original","mixed","dual"]
    weights = {}
    for arm in arms:
        if arm=="base":
            weights["base"]=None
            continue
        for seed in SEEDS:
            weights[f"{arm}-{seed}"]={"original":prior(seed),"mixed":R/"phase92-01"/seed,
                                      "dual":R/"phase93-01"/seed}[arm]
    cfg = dict(task=task,n=len(jobs),limit=limit,batch=size,greedy=True,source=digest,
               script=sha(Path(__file__)),predict=sha(LAB/"phase9_infer.py"),
               model=Path(read(SOURCE/"step512/config.json")["model"]).name,
               weights={k:read(v/"train.json")["weights"] if v else "base" for k,v in weights.items()},
               torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    path = ROOT/(task+".json")
    if not path.exists():
        save_json(path,cfg)
    require(read(path)==cfg,"Changed protocol")
    model,proc = load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side="left"
    adapters = attach_adapters(model,**read(TRAIN/"plan.json")["lora"])
    model.requires_grad_(False)
    model.eval()
    gen = GenerationConfig(do_sample=False,max_new_tokens=limit,eos_token_id=model.generation_config.eos_token_id,
                           pad_token_id=model.generation_config.pad_token_id)
    for key,d in weights.items():
        dest=ROOT/f"{task}-{key}.csv"
        verify=dest.with_suffix(".json")
        if verify.exists():
            info=read(verify)
            require(info["csv"]==sha(dest) and info["protocol"]==sha(path),"Changed output")
            continue
        t=time.monotonic()
        if d:
            reload_adapter(adapters,d/"adapter.safetensors")
            require(fingerprint(adapter_parameters(adapters))==cfg["weights"][key],key)
        set_adapter_mode(adapters,d is not None)
        part=dest.with_suffix(".part")
        with part.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(["id","raw"])
            for i in range(0,len(jobs),size):
                chunk=jobs[i:i+size]
                raw=predict(model,proc,gen,[(img,q) for _,img,q in chunk])
                for (uid,_,_),ans in zip(chunk,raw,strict=True):
                    w.writerow([uid,ans])
                if i%(size*32)==0:
                    f.flush()
                    print(task,key,i,len(jobs),round(time.monotonic()-t,1),flush=True)
        require(not dest.exists() or sha(dest)==sha(part),"Refuse to replace inconsistent predictions")
        if not dest.exists():
            part.rename(dest)
        save_json(verify,dict(csv=sha(dest),protocol=sha(path),seconds=time.monotonic()-t,
                              peak_gib=torch.cuda.max_memory_allocated()/2**30))
        print(key,"done",round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["count","grid"])
    run(p.parse_args().task)
