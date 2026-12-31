"""Paired RGB-only evaluation after locking all three NYU training runs."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig

from blink_depth import predict
from eval_nyu_opsd import read, tasks, nyu_choice
from phase62_gate import FACTOR, select
from train_nyu_opsd import (ROOT, attach_adapters, load_base, question, read_split, reload_adapter,
                            run_data, save_json, set_adapter_mode)

RUNS = ROOT/"runs"
POLICIES = ("uniform","kl","depth")
ALL = ("base",*POLICIES)


def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def audit(root):
    configs = {p:read(root/p/"config.json") for p in POLICIES}
    expected = configs["uniform"]
    sets,files={},{}
    reference=None
    for p,c in configs.items():
        if c["gate"]!=p or any(v!=expected[k] for k,v in c.items() if k!="gate"):
            raise ValueError("Run settings differ: "+p)
        run=root/p
        data=run_data(run,c)
        samples=read_split("train",data)
        flags=select(samples,c["train_sha256"],p_model(c),p)
        if flags!=read(run/"weights.json"):
            raise ValueError("Gating weights changed")
        sets[p]={k for k,v in flags.items() if v==FACTOR}
        stats=read(run/"summary.json")
        if not stats["reload_checked"] or stats["teacher_anchor_drift"]>1e-6 or stats["steps"]!=16:
            raise ValueError("Checkpoint check failed")
        traj=read(run/"rollouts.json")
        order=[(r["step"],r["image"]) for r in traj]
        if len(order)!=128 or len({r[1] for r in order})!=128 or (reference and order!=reference):
            raise ValueError("Batch mismatch")
        reference=order
        for step in range(1,17):
            batch=[r for r in traj if r["step"]==step]
            if len(batch)!=8:
                raise ValueError("Expected 8 images")
            denominator=sum(len(r["response_ids"])-1+flags[Path(r["image"]).stem] for r in batch)
            for r in batch:
                if r["first_weight"]!=flags[Path(r["image"]).stem] or r["batch_weight"]!=denominator:
                    raise ValueError("Weight mismatch")
        files[p]=hashlib.sha256((run/"adapter.safetensors").read_bytes()).hexdigest()
    if len(sets["depth"])!=25 or len(sets["kl"])!=25 or len(set(files.values()))!=3:
        raise ValueError("Unexpected selection size or identical adapters")
    save_json(root/"audit.json", dict(initial_sha256=expected["initial_sha256"],adapter_sha256=files,
              counts={k:len(v) for k,v in sets.items()},overlap=len(sets["kl"]&sets["depth"]),
              shared_batch_order=True,shared_hyperparameters=True,weights_verified=True))
    return expected


def p_model(config):
    return Path(config["model"])


def evaluation_set(root):
    data=run_data(root/"uniform",read(root/"uniform/config.json"))
    meta=read(data/"manifest.json")["examples"]
    dev={r["image"]:r for r in meta if r["split"]=="dev"}
    if len(dev)!=32 or len({r["scene"] for r in meta})!=160:
        raise ValueError("NYU train/dev split mismatch")
    for sample in read_split("dev",data):
        path,=sample["images"]
        r=dev.pop(path)
        q=question(sample,"student")
        if "Kinect" in q:
            raise ValueError("Teacher prompt in dev evaluation")
        yield "dev",r["id"],data/path,q,r["answer"],None
    if dev:
        raise ValueError("Missing development scenes")
    yield from tasks(root/"uniform")


def baseline():
    # 固定的历史基座预测。每次评估再做抽样原样回放，核对环境与输入。
    archive = RUNS/"phase5-nyu-lora-01/eval-20261229-003607/answers.csv"
    result={}
    for r in csv_rows(archive):
        result[r["group"],r["id"]]=dict(gold=r["gold"],**{k:r["base_"+k] for k in ("choice","raw","logp_A","logp_B","first")})
    for r in csv_rows(RUNS/"nyu-dev-compare-01/dev.csv"):
        if r["model"]=="base":
            result["dev",r["id"]]={k:r[k] for k in ("gold","choice","raw","logp_A","logp_B","first")}
    if len(result)!=296:
        raise ValueError("Baseline incomplete")
    return result


@torch.inference_mode()
def evaluate(root):
    info=audit(root)
    base=baseline()
    model,proc=load_base(p_model(info))
    adapters=attach_adapters(model,**info["lora"])
    config=GenerationConfig(do_sample=False,max_new_tokens=12,output_logits=True,return_dict_in_generate=True,
                            eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    ids=[proc.tokenizer.encode(c,add_special_tokens=False)[0] for c in "AB"]
    items=list(evaluation_set(root))
    if len(items)!=296 or {(g,k) for g,k,*_ in items}!=set(base):
        raise ValueError("Baseline IDs differ")
    for mode in ALL:
        target=root/(mode+"-eval.csv")
        if target.exists():
            raise FileExistsError(target)
        set_adapter_mode(adapters,mode!="base")
        if mode!="base":
            reload_adapter(adapters,root/mode/"adapter.safetensors")
        checked=set()
        with target.open("x",encoding="utf-8-sig",newline="") as f:
            for i,(group,k,path,q,gold,prior) in enumerate(items,1):
                if base[group,k]["gold"]!=gold or (prior is not None and prior!=base[group,k]["choice"]):
                    raise ValueError("Reference mismatch")
                if mode=="base" and group in checked:
                    r=base[group,k]
                else:
                    with Image.open(path) as opened:
                        rgb=opened.convert("RGB")
                    r=predict(model,proc,config,rgb,q,ids)
                    if group in ("nyu","dev"):
                        r["choice"]=nyu_choice(r["raw"])
                    if mode=="base":
                        ref=base[group,k]
                        if r["raw"]!=ref["raw"] or any(abs(float(ref[v])-r[v])>1e-5 for v in ("logp_A","logp_B")):
                            raise ValueError("Archived baseline failed spot check: "+k)
                        checked.add(group)
                margin=(float(r["logp_A"])-float(r["logp_B"]))*(1 if gold=="A" else -1)
                row=dict(group=group,id=k,gold=gold,choice=r["choice"],raw=r["raw"],logp_A=r["logp_A"],
                         logp_B=r["logp_B"],first=r["first"],ab_nll=math.log1p(math.exp(-margin)))
                if i==1:
                    writer=csv.DictWriter(f,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                if i%16==0 or i==len(items):
                    f.flush()
                    print(mode,group,i,len(items),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    evaluate(parser.parse_args().root.resolve(strict=True))
