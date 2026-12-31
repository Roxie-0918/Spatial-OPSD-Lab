"""A continuous five-epoch letter run with paired orders and persistent AdamW."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import transformers
from phase65_train import (BATCH, DATA, LIMIT, LORA, LR, SEED, adapter_parameters,
                           attach_adapters, checkpoint, digest, fingerprint,
                           load_base, optimize_batch, read_split, rollout, save_json)
from train_nyu_opsd import reload_adapter


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def train(out, resume=False):
    prior = DATA.parent/"phase65-01/letter"
    cfg = read(prior/"config.json")
    samples = read_split("train",DATA)
    if (len(samples)!=128 or len({r["images"][0] for r in samples})!=128
            or any(r["label"] for r in samples) or cfg["train_sha256"]!=digest(DATA/"train.jsonl")):
        raise ValueError("Unexpected training data")
    if any(cfg[k]!=v for k,v in dict(seed=SEED,lr=LR,lora=LORA,scenes_per_step=BATCH,
                                      max_new_tokens=LIMIT,mode="letter",clip=1,weight_decay=0).items()):
        raise ValueError("Configuration differs from Phase 6.5")
    cfg.update(epochs=5,shuffle="fresh permutation from seed + epoch - 1",torch=torch.__version__,
               transformers=transformers.__version__,script_sha256=digest(Path(__file__)),
               gpu=torch.cuda.get_device_name(),prior_final=read(prior/"summary.json")["final_sha256"])
    torch.manual_seed(SEED)
    model,proc=load_base(Path(cfg["model"]))
    adapters=attach_adapters(model,**LORA)
    params=adapter_parameters(adapters)
    if (fingerprint(params)!=cfg["initial_sha256"] or
            {id(p) for p in params.values()}!={id(p) for p in model.parameters() if p.requires_grad}):
        raise RuntimeError("Unexpected adapter initialization")
    optimizer=torch.optim.AdamW(params.values(),lr=LR,weight_decay=0)
    start=1
    if resume:
        if read(out/"config.json")!=cfg:
            raise ValueError("Cannot resume with different settings")
        while (out/f"epoch{start}/summary.json").is_file():
            start+=1
        if start>1:
            last=out/f"epoch{start-1}"
            reload_adapter(adapters,last/"adapter.safetensors")
            if fingerprint(params)!=read(last/"summary.json")["final_sha256"]:
                raise ValueError("Adapter changed")
            optimizer.load_state_dict(torch.load(last/"optimizer.pt",map_location="cpu",weights_only=True))
    else:
        out.mkdir(parents=True,exist_ok=False)
        save_json(out/"config.json",cfg)
    torch.manual_seed(SEED)
    for epoch in range(start,6):
        ordered=samples.copy()
        random.Random(SEED+epoch-1).shuffle(ordered)
        dest=out/f"epoch{epoch}"
        dest.mkdir(exist_ok=resume)
        records,steps=[],[]
        before=fingerprint(params)
        torch.cuda.reset_peak_memory_stats()
        clock=time.perf_counter()
        for step,i in enumerate(range(0,len(ordered),BATCH),1):
            batch=rollout(ordered[i:i+BATCH],"letter",model,proc,adapters)
            loss,grad,count,current=optimize_batch(batch,model,adapters,params,optimizer,(),[1.]*len(batch))
            if step==1:
                anchor=current
            records.extend(dict(step=step,**r) for _,_,_,r in batch)
            steps.append(dict(step=step,loss=loss,grad_norm=grad,tokens=count))
            if step==1 or step%8==0:
                save_json(dest/"steps.json",steps)
                save_json(dest/"rollouts.json",records)
                print(epoch,step,round(loss,6),round(time.perf_counter()-clock,1),flush=True)
            del batch
        drift=checkpoint(dest/"adapter.safetensors",model,adapters,params,anchor)
        torch.save(optimizer.state_dict(),dest/"optimizer.pt")
        after=fingerprint(params)
        if before==after or {int(v["step"].item()) for v in optimizer.state.values()}!={epoch*32}:
            raise RuntimeError("Expected continuous AdamW updates")
        summary=dict(epoch=epoch,initial_sha256=before,final_sha256=after,teacher_anchor_drift=drift,
                     steps=len(steps),updates=epoch*32,tokens=sum(r["tokens"] for r in steps),
                     rollouts=len(records),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                     seconds=time.perf_counter()-clock,reload_checked=True)
        if epoch==1:
            summary["same_as_phase65"]=after==cfg["prior_final"]
        save_json(dest/"summary.json",summary)
        print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--resume",action="store_true",help="Restart at the first unfinished epoch")
    args=p.parse_args()
    train(args.out.resolve(),args.resume)
