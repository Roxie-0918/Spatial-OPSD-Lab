"""Expose each training board to both equivalent paths in the same optimizer update."""
import argparse
import csv
import random
import time
from pathlib import Path

import torch
from transformers import GenerationConfig
from PIL import Image
from phase92_train import (ROOT as MIXED, split, prior, SEEDS, LAB, R, TRAIN, PLAN, SOURCE, sha, read, require,
    save_json, grid_items, reverse, transform, load_base, predict, attach_adapters, adapter_parameters,
    fingerprint, reload_adapter, set_adapter_mode)
from phase9_route import sample, optimize_batch, checkpoint

ROOT = R/"phase93-01"
SPEC = dict(seeds=list(SEEDS),test_seed=9301,pairs=80,steps=120,boards_per_update=2,responses_per_update=4,
            primary="both equivalent orders correct on the same unseen board",
            secondary="all four responses correct per swapped board pair; paraphrase and gray",
            exposure="two orders per board, twice the trajectories, unchanged optimizer step count",
            selection="final only, identical seed, training images, pair scheduling and teacher")


def dataset():
    examples,_,ms = split()
    require(ms==read(MIXED/"split.json"),"Mixed split changed")
    original = read(TRAIN/"split.json")
    excluded = set(ms["new_glyphs"]).union(*original["glyphs"].values())
    require(len(excluded)==2520,"Expected isolated test")
    train = [(r,img) for r,(_,img) in zip(original["train"],examples,strict=True)]
    selected = set()
    test = []
    for r,img in grid_items(SPEC["test_seed"],SPEC["pairs"],exclude=excluded,selected=selected):
        if r["task"]!="route":
            continue
        locate,alt = transform(r["prompt"])
        test.append((dict(id="final-"+r["id"],pair="final-"+r["pair"],gold=r["gold"],image_sha256=r["image_sha256"],
                          original=r["prompt"],reverse=reverse(r["prompt"]),locate=locate,wording=alt),img))
    require(len(selected)==720 and not excluded&selected and len(test)==160,"Overlapping glyphs")
    result = dict(glyphs=sorted(selected),test=[r for r,_ in test])
    if not ROOT.exists():
        ROOT.mkdir()
        save_json(ROOT/"split.json",result)
        save_json(ROOT/"protocol.json",dict(**SPEC,script=sha(Path(__file__)),split=sha(ROOT/"split.json"),
                                         source=sha(TRAIN/"split.json"),mixed=sha(MIXED/"split.json")))
    require(result==read(ROOT/"split.json") and read(ROOT/"protocol.json")["script"]==sha(Path(__file__)),"Protocol drift")
    return train,test


def train(seed,out,examples,model,proc,adapters,params):
    opt = torch.optim.AdamW(params.values(),lr=PLAN["lr"],weight_decay=0)
    indices = list(range(120))
    random.Random(int(seed)).shuffle(indices)
    steps = []
    start = time.monotonic()
    for step,i in enumerate(indices,1):
        items = []
        for r,img in examples[2*i:2*i+2]:
            require("gold" not in r and transform(r["route"])[0]==r["locate"],r["id"])
            items.extend([(r,img),(dict(r,route=reverse(r["route"]),id=r["id"]+"-rev"),img)])
        batch = sample(model,proc,adapters,items)
        loss,grad,n,current = optimize_batch(batch,model,adapters,params,opt,())
        if step==1:
            anchor = current
        steps.append(dict(step=step,loss=loss,grad_norm=grad,tokens=n,rollouts=[x[3] for x in batch]))
        del batch
        if step==1 or step%20==0:
            save_json(out/"steps.json",steps)
            print(seed,step,round(loss,4),round(time.monotonic()-start,1),flush=True)
    drift = checkpoint(out/"adapter.safetensors",model,adapters,params,anchor)
    require({int(x["step"].item()) for x in opt.state.values()}=={120},"Incomplete optimizer")
    save_json(out/"train.json",dict(steps=sha(out/"steps.json"),weights=fingerprint(params),drift=drift,
                                    train_seconds=time.monotonic()-start))


@torch.inference_mode()
def evaluate(seed,out,examples,model,proc,adapters):
    cfg = GenerationConfig(do_sample=False,max_new_tokens=PLAN["max_tokens"],
                eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    with (out/"scores.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm","id","original","reverse","wording","gray"])
        for arm in (["base"] if seed=="913" else [])+["original","mixed","dual"]:
            src = {"base":prior(seed),"original":prior(seed),"mixed":MIXED/seed,"dual":out}[arm]
            reload_adapter(adapters,src/"adapter.safetensors")
            require(fingerprint(adapter_parameters(adapters))==read(src/"train.json")["weights"],arm)
            set_adapter_mode(adapters,arm!="base")
            cache = {}
            for i in range(0,len(examples),4):
                part = examples[i:i+4]
                cols = [predict(model,proc,cfg,[(img,r[key]) for r,img in part]) for key in ("original","reverse","wording")]
                for (r,img),a,b,c in zip(part,*cols,strict=True):
                    q = r["original"]
                    if q not in cache:
                        cache[q] = predict(model,proc,cfg,[(Image.new("RGB",img.size,(128,)*3),q)])[0]
                    w.writerow([arm,r["id"],a,b,c,cache[q]])
            f.flush()
            print(seed,"eval",arm,flush=True)


def run(seed,resume):
    torch.manual_seed(int(seed))
    examples,test = dataset()
    ref = read(prior(seed)/"plan.json")
    require(dict(PLAN,seed=int(seed))=={k:ref[k] for k in PLAN},"Hyperparameters")
    model,proc = load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side = "left"
    adapters = attach_adapters(model,**PLAN["lora"])
    params = adapter_parameters(adapters)
    require(fingerprint(params)==ref["initial"],"Seed mismatch")
    out = ROOT/seed
    if not resume:
        out.mkdir()
        save_json(out/"match.json",dict(initial=ref["initial"],reference=sha(prior(seed)/"plan.json"),
                                       protocol=sha(ROOT/"protocol.json")))
        train(seed,out,examples,model,proc,adapters,params)
    model.eval()
    evaluate(seed,out,test,model,proc,adapters)
    save_json(out/"verified.json",dict(scores=sha(out/"scores.csv"),train=sha(out/"train.json"),
                                     peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",choices=SEEDS)
    p.add_argument("--eval-only",action="store_true")
    args = p.parse_args()
    run(args.seed,args.eval_only)
