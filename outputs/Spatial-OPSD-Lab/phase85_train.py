"""Seven label-selected training scenes. Continuous paired on-policy LoRA diagnostic."""
import argparse
import random
import time
from pathlib import Path

import torch
import transformers
from phase65_train import (DATA, LIMIT, LORA, LR, SEED, adapter_parameters, attach_adapters,
                           checkpoint, digest, fingerprint, load_base, optimize_batch,
                           read_split, rollout, save_json)
from phase66_train import read
from phase67_eval import evaluate

# Diagnostic subset established in Phase 6.8 using gold labels. No gold enters the loss.
SCENES = ("nyu-0036", "nyu-0355", "nyu-0378", "nyu-0922", "nyu-1162", "nyu-1290", "nyu-1364")
MARKS = (32,128,256,512)


def schedule():
    rng=random.Random(SEED)
    result=[]
    while len(result)<MARKS[-1]:
        ids=list(SCENES)
        rng.shuffle(ids)
        result.extend(ids)
    return result[:MARKS[-1]]


def train(out):
    ref=read(DATA.parent/"phase66-01/config.json")
    plan=schedule()
    samples=read_split("train",DATA)
    lookup={Path(r["images"][0]).stem:r for r in samples}
    if (len(samples)!=len(lookup) or len(samples)!=128 or any(r["label"] for r in samples)
            or ref["train_sha256"]!=digest(DATA/"train.jsonl")
            or tuple(read(DATA.parent/"phase68-01/summary.json")["stable_ids"])!=SCENES
            or not set(SCENES)<=lookup.keys()):
        raise ValueError("Training split or diagnostic selection mismatch")
    for k,v in dict(seed=SEED,lora=LORA,lr=LR,max_new_tokens=LIMIT,clip=1,weight_decay=0,
                    torch=torch.__version__,transformers=transformers.__version__).items():
        if ref[k]!=v:
            raise ValueError("Changed setting: "+k)
    cfg={k:v for k,v in ref.items() if k not in ("epochs","prior_final","shuffle")}
    cfg.update(scenes_per_step=1,selection="label-informed diagnostic: teacher both correct, base not both",
               scenes=SCENES,marks=MARKS,shuffle="fresh permutation per seven steps, single RNG",
               gpu=torch.cuda.get_device_name(),script_sha256=digest(Path(__file__)))
    torch.manual_seed(SEED)
    model,proc=load_base(Path(cfg["model"]))
    adapters=attach_adapters(model,**LORA)
    params=adapter_parameters(adapters)
    if (fingerprint(params)!=ref["initial_sha256"] or
            {id(p) for p in params.values()}!={id(p) for p in model.parameters() if p.requires_grad}):
        raise ValueError("Unexpected trainable parameters or initial tensors")
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"config.json",cfg)
    save_json(out/"schedule.json",plan)
    opt=torch.optim.AdamW(params.values(),lr=LR,weight_decay=0)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    steps=[]
    before=cfg["initial_sha256"]
    for step,sid in enumerate(plan,1):
        batch=rollout([lookup[sid]],"letter",model,proc,adapters)
        loss,grad,n,current=optimize_batch(batch,model,adapters,params,opt,())
        if step==1:
            anchor=current
        steps.append(dict(step=step,id=sid,tokens=n,loss=loss,grad_norm=grad,
                          rollouts=[r for _,_,_,r in batch]))
        del batch
        if step==1 or step%16==0:
            save_json(out/"steps.json",steps)
            print("train",step,sid,round(loss,6),round(time.perf_counter()-start,1),flush=True)
        if step in MARKS:
            d=out/f"step{step}"
            d.mkdir()
            save_json(d/"config.json",dict(cfg,updates=step))
            drift=checkpoint(d/"adapter.safetensors",model,adapters,params,anchor)
            after=fingerprint(params)
            if after==before or {int(x["step"].item()) for x in opt.state.values()}!={step}:
                raise RuntimeError("Expected continuous AdamW updates")
            save_json(d/"summary.json",dict(updates=step,previous_sha256=before,final_sha256=after,
                      teacher_anchor_drift=drift,reload_checked=True,
                      tokens=sum(x["tokens"] for x in steps),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                      seconds=time.perf_counter()-start))
            before=after


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--eval-only",action="store_true")
    args=parser.parse_args()
    out=args.out.resolve()
    if not args.eval_only:
        train(out)
        torch.cuda.empty_cache()
    evaluate(out,[f"step{m}" for m in MARKS])
