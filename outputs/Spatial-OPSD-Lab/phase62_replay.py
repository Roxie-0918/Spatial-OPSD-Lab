"""Evaluate all final adapters with the same unweighted teacher and prefixes."""
import argparse
import csv
import math
from pathlib import Path

import torch
from PIL import Image

from phase62_eval import POLICIES, ALL, audit, read
from train_nyu_opsd import (adapter_parameters, attach_adapters, build_inputs, load_base, question,
                            read_split, reload_adapter, run_data, save_json, set_adapter_mode,
                            token_log_distributions, reverse_kl)


@torch.no_grad()
def replay(root):
    info=audit(root)
    data=run_data(root/"uniform",info)
    samples={r["images"][0]:r for r in read_split("train",data)}
    records=read(root/"uniform/rollouts.json")
    trajectories=[r["response_ids"] for r in records]
    weights={p:read(root/p/"weights.json") for p in POLICIES}
    model,proc=load_base(Path(info["model"]))
    adapters=attach_adapters(model,**info["lora"])
    params=adapter_parameters(adapters)
    states={}
    for p in POLICIES:
        reload_adapter(adapters,root/p/"adapter.safetensors")
        states[p]={k:v.detach().clone() for k,v in params.items()}
    rows=[]
    with (root/"replay.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        for i,record in enumerate(records):
            path=record["image"]
            k=Path(path).stem
            sample=samples.pop(path)
            with Image.open(data/path) as f:
                rgb=f.convert("RGB")
            response=torch.tensor([trajectories[i]],device=model.device)
            student=build_inputs(proc,model.device,rgb,question(sample,"student"))
            teacher=build_inputs(proc,model.device,rgb,question(sample,"teacher"))
            set_adapter_mode(adapters,False)
            t=token_log_distributions(model,teacher,response).double().log_softmax(-1)
            row=dict(id=k,n=response.numel(),depth=weights["depth"][k],kl=weights["kl"][k])
            for name in ALL:
                if name!="base":
                    set_adapter_mode(adapters,True)
                    for key,v in params.items():
                        v.copy_(states[name][key])
                s=token_log_distributions(model,student,response).double().log_softmax(-1)
                values=reverse_kl(s,t)
                if not torch.isfinite(values).all() or values.min().item() < -1e-8:
                    raise ValueError(k)
                row[name+"_sum"]=values.sum().item()
                row[name+"_first"]=values[0].item()
            rows.append(row)
            if i==0:
                writer=csv.DictWriter(stream,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            if (i+1)%16==0:
                stream.flush()
                print("Replay",i+1,flush=True)
    if samples:
        raise ValueError("Missing samples")
    result={}
    for group,subset in (("all",rows),("depth",[r for r in rows if r["depth"]==4]),
                         ("kl",[r for r in rows if r["kl"]==4])):
        n=sum(r["n"] for r in subset)
        result[group]=dict(images=len(subset),tokens=n)
        for name in ALL:
            result[group][name]=dict(token_mean=math.fsum(r[name+"_sum"] for r in subset)/n,
                                     first_mean=math.fsum(r[name+"_first"] for r in subset)/len(subset))
    result["prefix_differences_vs_uniform"]={p:sum(x!=r["response_ids"] for x,r in zip(
        trajectories,read(root/p/"rollouts.json"),strict=True)) for p in POLICIES}
    save_json(root/"replay.json",result)
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    replay(parser.parse_args().root.resolve())
