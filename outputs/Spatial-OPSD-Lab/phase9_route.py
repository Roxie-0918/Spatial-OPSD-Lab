"""Distill a row/column prompt into a direction prompt on new MNIST grids."""
import argparse
import csv
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from PIL import Image
import torch
from transformers import GenerationConfig
from phase9_data import grid_items, WORK
from phase9_infer import predict, SOURCE, read, sha
from phase87_lock import LAB, require
from phase65_train import (attach_adapters, adapter_parameters, load_base, fingerprint, checkpoint, save_json,
                           build_inputs, generate_response, optimize_batch, set_adapter_mode)
from train_nyu_opsd import reload_adapter

PLAN = dict(seed=913, train_seed=914, eval_seed=915, train_pairs=120, eval_pairs=80,
            batch_size=2, steps=120, lr=1e-4, weight_decay=0, clip=1, max_tokens=6,
            lora=dict(rank=8,alpha=16,last_layers=8), backbone="Qwen3-VL-2B-Instruct",
            primary="both images correct on a fresh route pair, one final checkpoint",
            controls=["wording","locate","gray"], teacher="frozen base with derived target coordinates",
            student="same RGB with two-step prompt", loss="on-policy reverse KL, full vocabulary, EOS excluded")

DIRECTIONS = dict(up=(-1,0),down=(1,0),left=(0,-1),right=(0,1))


def transform(q):
    moves = re.findall(r"cell (up|down|left|right)\b",q)
    require(len(moves)==2,"Expected two moves")
    y,x = [2+sum(DIRECTIONS[m][j] for m in moves) for j in (0,1)]
    require(x in (1,3) and y in (1,3),"Grid endpoint")
    teacher = (f"What handwritten digit is in row {y}, column {x} of the grid? Count rows from the top and columns "
               "from the left, starting at 1. Reply with the digit only.")
    alternate = (f"Beginning in the middle square, go {moves[0]} by one square, then go {moves[1]} by one square. "
                 "Read the numeral at that destination. Give only the digit.")
    return teacher,alternate


def build_split(out):
    # Verify that regeneration exactly matches the previous pilot. Reserve every original test glyph.
    known = {}
    with (LAB/"runs/phase9-grid-01/scores.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            known[r["id"]] = r["image_sha256"]
    pilot = set()
    for r,_ in grid_items(selected=pilot):
        require(known.pop(r["id"])==r["image_sha256"],"Pilot drift")
    require(not known and len(pilot)==360,"Pilot mismatch")
    hashes = {"pilot":sorted(pilot)}
    groups = {}
    for split in ("eval","train"):
        selected = set()
        samples = []
        for r,img in grid_items(PLAN[split+"_seed"],PLAN[split+"_pairs"],split=="train",pilot,selected):
            if r["task"]!="route":
                continue
            teacher,variant = transform(r["prompt"])
            row = dict(id=split+"-"+r["id"],pair=split+"-"+r["pair"],image_sha256=r["image_sha256"],
                       route=r["prompt"],locate=teacher,wording=variant)
            if split=="eval":
                row.update(gold=r["gold"])
            samples.append((row,img))
        require(not pilot & selected and len(selected)==9*PLAN[split+"_pairs"],"Glyph overlap")
        hashes[split] = sorted(selected)
        pilot.update(selected)
        groups[split] = samples
    require(len({r["image_sha256"] for s in groups.values() for r,_ in s})==400,"Repeated board")
    require(all("gold" not in r for r,_ in groups["train"]),"Training labels")
    out.mkdir(exist_ok=False)
    save_json(out/"split.json",dict(glyphs=hashes,train=[r for r,_ in groups["train"]],eval=[r for r,_ in groups["eval"]]))
    return groups


@torch.no_grad()
def sample(model,proc,adapters,examples):
    set_adapter_mode(adapters,True)
    result = []
    for r,img in examples:
        s = build_inputs(proc,model.device,img,r["route"])
        t = build_inputs(proc,model.device,img,r["locate"])
        ids,eos = generate_response(model,dict(s),PLAN["max_tokens"])
        log = dict(id=r["id"],response_ids=ids[0].tolist(),eos=eos,text=proc.tokenizer.decode(ids[0].tolist(),skip_special_tokens=True))
        result.append((s,t,ids,log))
    return result


def train(out,model,proc,adapters,params,examples):
    opt = torch.optim.AdamW(params.values(),lr=PLAN["lr"],weight_decay=0)
    pairs = list(range(PLAN["train_pairs"]))
    random.Random(PLAN["seed"]).shuffle(pairs)
    steps = []
    t0 = time.monotonic()
    for step,i in enumerate(pairs,1):
        batch = sample(model,proc,adapters,examples[2*i:2*i+2])
        loss,grad,n,current = optimize_batch(batch,model,adapters,params,opt,())
        if step==1:
            anchor = current
        steps.append(dict(step=step,loss=loss,grad_norm=grad,tokens=n,rollouts=[r for _,_,_,r in batch]))
        del batch
        if step==1 or step%10==0:
            save_json(out/"steps.json",steps)
            print("train",step,round(loss,5),round(time.monotonic()-t0,1),flush=True)
    drift = checkpoint(out/"adapter.safetensors",model,adapters,params,anchor)
    require({int(x["step"].item()) for x in opt.state.values()}=={PLAN["steps"]},"Wrong update count")
    return dict(drift=drift,weights=fingerprint(params),steps=sha(out/"steps.json"),train_seconds=time.monotonic()-t0)


@torch.inference_mode()
def evaluate(out,model,proc,adapters,examples):
    cfg = GenerationConfig(do_sample=False,max_new_tokens=PLAN["max_tokens"],
        eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    with (out/"scores.csv").open("x",encoding="utf-8-sig",newline="") as f:
        fields = ["arm","id","pair","task","gold","rgb","gray"]
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for arm in ("base","new_lora"):
            set_adapter_mode(adapters,arm=="new_lora")
            cache = {}
            for mode in ("route","wording","locate"):
                for i in range(0,len(examples),4):
                    part = examples[i:i+4]
                    for r,img in part:
                        if r[mode] not in cache:
                            cache[r[mode]] = predict(model,proc,cfg,[(Image.new("RGB",img.size,(128,)*3),r[mode])])[0]
                    preds = predict(model,proc,cfg,[(img,r[mode]) for r,img in part])
                    for (r,_),raw in zip(part,preds,strict=True):
                        w.writerow(dict(arm=arm,id=r["id"],pair=r["pair"],task=mode,gold=r["gold"],rgb=raw,gray=cache[r[mode]]))
                f.flush()
                print("evaluated",arm,mode,flush=True)


def run(out,resume):
    torch.manual_seed(PLAN["seed"])
    ref = read(SOURCE/"step512/config.json")
    if resume:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=out.parent) as tmp:
            groups = build_split(Path(tmp)/"check")
            require(sha(Path(tmp)/"check/split.json")==sha(out/"split.json"),"Split changed")
    else:
        groups = build_split(out)
    model,proc = load_base(Path(ref["model"]))
    proc.tokenizer.padding_side = "left"
    adapters = attach_adapters(model,**PLAN["lora"])
    params = adapter_parameters(adapters)
    require({id(p) for p in params.values()}=={id(p) for p in model.parameters() if p.requires_grad},"Trainable parameters")
    if not resume:
        save_json(out/"plan.json",dict(**PLAN,initial=fingerprint(params),split=sha(out/"split.json"),
                  script=sha(Path(__file__)),source=sha(LAB/"phase9_data.py"),
                  train_inputs={p.name:sha(p) for p in WORK.glob("train-*-ubyte.gz")}))
        result = train(out,model,proc,adapters,params,groups["train"])
        require(result["weights"]!=read(out/"plan.json")["initial"],"No parameter update")
        save_json(out/"train.json",result)
    result = read(out/"train.json")
    reload_adapter(adapters,out/"adapter.safetensors")
    require(fingerprint(params)==result["weights"],"Adapter mismatch")
    model.eval()
    evaluate(out,model,proc,adapters,groups["eval"])
    require(fingerprint(params)==result["weights"],"Drift")
    save_json(out/"verified.json",dict(scores=sha(out/"scores.csv"),plan=sha(out/"plan.json"),train=sha(out/"train.json"),
              peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--eval-only",action="store_true")
    args = p.parse_args()
    run(args.out,args.eval_only)
