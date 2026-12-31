"""Paired control: change the order of orthogonal moves for exactly one image per training pair."""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import GenerationConfig
from phase9_route import (PLAN, SOURCE, LAB, sha, read, require, save_json, transform, train,
                          load_base, attach_adapters, adapter_parameters, set_adapter_mode,
                          build_split, fingerprint, reload_adapter, predict)
from phase9_order import reverse
from phase9_data import grid_items
from phase9_report import TRAIN, SEEDS, R

ROOT = R/"phase92-01"
SPEC = dict(seeds=list(SEEDS),fresh_seed=9201,fresh_pairs=40,
            primary="fresh: both commuted instructions correct on the same board",
            secondary="all four answers correct (two boards by two equivalent instructions)",
            intervention="reverse the student moves for variant 1 only; no change to teacher",
            checkpoint="final step 120 for every seed; no selection")


def prior(seed):
    return TRAIN if seed=="913" else R/f"phase9-route-{seed}"


def split():
    with TemporaryDirectory(dir=R) as tmp:
        rebuilt = Path(tmp)/"source"
        groups = build_split(rebuilt)
        require(sha(rebuilt/"split.json")==sha(TRAIN/"split.json"),"Prior data drift")
    changed = []
    for index,(row,img) in enumerate(groups["train"]):
        if index%2:
            require(row["pair"]==changed[-1][0]["pair"] and row["route"]==changed[-1][0]["route"],row["id"])
            q = reverse(row["route"])
            teach,alternate = transform(q)
            require(teach==row["locate"],"Teacher mismatch")
            row = dict(row,route=q,wording=alternate)
        changed.append((row,img))
    require(Counter(x["route"] for x,_ in groups["train"])==Counter(x["route"] for x,_ in changed),"Prompt frequency")
    seen = set().union(*read(TRAIN/"split.json")["glyphs"].values())
    glyphs = set()
    fresh = []
    for item,img in grid_items(SPEC["fresh_seed"],SPEC["fresh_pairs"],exclude=seen,selected=glyphs):
        if item["task"]!="route":
            continue
        fresh.append((dict(id="fresh-"+item["id"],pair="fresh-"+item["pair"],image_sha256=item["image_sha256"],
                           gold=item["gold"],route=item["prompt"]),img))
    require(not seen & glyphs and len(glyphs)==360 and len(fresh)==80,"Data overlap")
    test = [(dict(r,group=g),img) for g,examples in (("prior",groups["eval"]),("fresh",fresh)) for r,img in examples]
    manifest = dict(train=[r for r,_ in changed],test=[r for r,_ in test],new_glyphs=sorted(glyphs))
    return changed,test,manifest


def initialize():
    examples,_,manifest = split()
    ROOT.mkdir(exist_ok=False)
    save_json(ROOT/"split.json",manifest)
    save_json(ROOT/"protocol.json",dict(**SPEC,split=sha(ROOT/"split.json"),
        source=sha(TRAIN/"split.json"),script=sha(Path(__file__)),training_code=sha(LAB/"phase9_route.py")))
    print("Frozen",len(examples),len(manifest["test"]),flush=True)


@torch.inference_mode()
def evaluate(model,proc,adapters,examples,out,seed):
    cfg = GenerationConfig(do_sample=False,max_new_tokens=PLAN["max_tokens"],
            eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    with (out/"scores.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm","id","original","reverse"])
        for arm in (["base"] if seed=="913" else [])+["original","mixed"]:
            if arm=="mixed":
                src = out
                data = examples
            else:
                src = prior(seed)
                data = [(r,img) for r,img in examples if r["group"]=="fresh"]
            reload_adapter(adapters,src/"adapter.safetensors")
            require(fingerprint(adapter_parameters(adapters))==read(src/"train.json")["weights"],arm)
            set_adapter_mode(adapters,arm!="base")
            for i in range(0,len(data),4):
                batch = data[i:i+4]
                a,b = [predict(model,proc,cfg,[(img,fn(r["route"])) for r,img in batch]) for fn in (str,reverse)]
                for (r,_),one,two in zip(batch,a,b,strict=True):
                    w.writerow([arm,r["id"],one,two])
            f.flush()
            print(seed,arm,len(data),flush=True)


def run(seed,eval_only):
    t0 = time.monotonic()
    if not ROOT.exists():
        initialize()
    protocol = read(ROOT/"protocol.json")
    require(sha(ROOT/"split.json")==protocol["split"] and sha(Path(__file__))==protocol["script"],"Phase 9.2 changed")
    PLAN["seed"] = int(seed)
    torch.manual_seed(int(seed))
    examples,test,manifest = split()
    require(manifest==read(ROOT/"split.json"),"Changed assignment")
    ref = read(prior(seed)/"plan.json")
    require(all(ref[k]==v for k,v in PLAN.items()),"Hyperparameters")
    model,proc = load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side = "left"
    adapters = attach_adapters(model,**PLAN["lora"])
    params = adapter_parameters(adapters)
    require(fingerprint(params)==ref["initial"],"Initialization mismatch")
    out = ROOT/seed
    if not eval_only:
        out.mkdir()
        save_json(out/"match.json",dict(initial=ref["initial"],reference=sha(prior(seed)/"plan.json"),
                                       protocol=sha(ROOT/"protocol.json")))
        result = train(out,model,proc,adapters,params,examples)
        save_json(out/"train.json",result)
    model.eval()
    evaluate(model,proc,adapters,test,out,seed)
    save_json(out/"verified.json",dict(scores=sha(out/"scores.csv"),train=sha(out/"train.json"),
             peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-t0))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed",choices=SEEDS)
    parser.add_argument("--eval-only",action="store_true")
    args = parser.parse_args()
    run(args.seed,args.eval_only)
