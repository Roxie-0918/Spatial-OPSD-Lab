"""Compare saved NYU adapters on the same 32 new development scenes. No test scoring."""
import argparse
import csv
import hashlib
import math
import statistics
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig

from blink_depth import predict
from eval_nyu_opsd import nyu_choice, read
from train_nyu_opsd import (ROOT, DATA, attach_adapters, load_base, question, read_split,
                            reload_adapter, run_data, save_json, set_adapter_mode)

RUNS = ROOT/"runs"
DATA128 = RUNS/"nyu-128"
MODELS = {"lr1e5":RUNS/"nyu-lr-1e-5", "lr3e5":RUNS/"phase5-nyu-lora-01",
          "lr1e4":RUNS/"nyu-lr-1e-4", "expanded":RUNS/"nyu-opsd-128-01"}


def audit():
    old = read(DATA/"manifest.json")["examples"]
    expanded = read(DATA128/"manifest.json")["examples"]
    dev = {r["image"]:r for r in expanded if r["split"]=="dev"}
    holdout = {r["scene"] for r in old if r["split"]=="eval"}
    if len(dev)!=32 or len({r["scene"] for r in expanded})!=160 or holdout & {r["scene"] for r in expanded}:
        raise ValueError("Development scenes must be disjoint from train and original holdout")
    configs = {}
    reference = None
    for name, run in MODELS.items():
        info = read(run/"config.json")
        configs[name]=info
        data = run_data(run, info)
        records = read(run/"rollouts.json")
        seen = {r["image"] for r in records}
        if seen != {s["images"][0] for s in read_split("train",data)} or seen & dev.keys():
            raise ValueError("Unexpected train split")
        if len(seen)!=len(records) or not read(run/"summary.json")["reload_checked"]:
            raise ValueError("Incomplete adapter")
        if name != "expanded":
            trajectories = [(r["image"],r["response_ids"]) for r in records]
            if reference is not None and trajectories != reference:
                raise ValueError("Learning rate trials differ in training prefixes")
            reference = trajectories
    for key in ("model","lora","seed","batch","max_new_tokens","epochs"):
        if any(c[key]!=configs["expanded"][key] for c in configs.values()):
            raise ValueError(key)
    return dev,configs


@torch.inference_mode()
def compare(out):
    dev,configs = audit()
    samples = read_split("dev",DATA128)
    if len(samples)!=32 or {r["images"][0] for r in samples}!=dev.keys():
        raise ValueError("Invalid dev file")
    out.mkdir(parents=True,exist_ok=False)
    model,proc = load_base(Path(configs["expanded"]["model"]))
    adapters = attach_adapters(model,**configs["expanded"]["lora"])
    config = GenerationConfig(do_sample=False,max_new_tokens=12,output_logits=True,return_dict_in_generate=True,
                              eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    ids = [proc.tokenizer.encode(c,add_special_tokens=False)[0] for c in "AB"]
    results,base={},{}
    with (out/"dev.csv").open("x",newline="",encoding="utf-8-sig") as f:
        writer=None
        for name in ["base",*MODELS,"teacher"]:
            if name in MODELS:
                reload_adapter(adapters,MODELS[name]/"adapter.safetensors")
            set_adapter_mode(adapters,name in MODELS)
            rows=[]
            for sample in samples:
                image,=sample["images"]
                rgb=Image.open(DATA128/image).convert("RGB")
                q=question(sample,"teacher" if name=="teacher" else "student")
                if ("Kinect" in q)!=(name=="teacher"):
                    raise ValueError("Wrong prompt branch")
                output=predict(model,proc,config,rgb,q,ids)
                gold=dev[image]["answer"]
                choice=nyu_choice(output["raw"])
                if name=="base":
                    base[image]=choice
                margin=(output["logp_A"]-output["logp_B"])*(1 if gold=="A" else -1)
                row=dict(model=name,id=dev[image]["id"],gold=gold,choice=choice,raw=output["raw"],
                         base_choice=base[image],correct=int(gold==choice),ab_nll=math.log1p(math.exp(-margin)),
                         logp_A=output["logp_A"],logp_B=output["logp_B"],first=output["first"])
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
            f.flush()
            results[name]=dict(correct=sum(r["correct"] for r in rows), n=len(rows),
                unparsed=sum(not r["choice"] for r in rows),
                fixed=sum(r["correct"] and r["base_choice"]!=r["gold"] for r in rows),
                hurt=sum(not r["correct"] and r["base_choice"]==r["gold"] for r in rows),
                mean_ab_nll=statistics.mean(r["ab_nll"] for r in rows),
                first_not_letter=sum(r["first"] not in ids for r in rows))
            if name in MODELS:
                results[name].update(lr=configs[name]["lr"], run=MODELS[name].name,
                    sha256=hashlib.sha256((MODELS[name]/"adapter.safetensors").read_bytes()).hexdigest())
            print(name,results[name],flush=True)
    save_json(out/"scores.json",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path, default=RUNS/"nyu-dev-compare-01")
    compare(parser.parse_args().out.resolve())
