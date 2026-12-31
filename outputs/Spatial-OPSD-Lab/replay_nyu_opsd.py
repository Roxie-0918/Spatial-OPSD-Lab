"""Replay the same stored prefixes against the base, trained student, and frozen teacher."""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from train_nyu_opsd import (run_data, attach_adapters, build_inputs, load_base, question, read_split,
                            reload_adapter, reverse_kl, save_json, set_adapter_mode, token_log_distributions)
from eval_nyu_opsd import read


@torch.no_grad()
def replay(run):
    config = read(run/"config.json")
    model,proc = load_base(Path(config["model"]))
    adapters = attach_adapters(model, **config["lora"])
    reload_adapter(adapters, run/"adapter.safetensors")
    data = run_data(run, config)
    examples = {x["images"][0]:x for x in read_split("train",data)}
    rows = []
    for record in read(run/"rollouts.json"):
        path = record["image"]
        sample = examples.pop(path)
        rgb = Image.open(data/path).convert("RGB")
        response = torch.tensor([record["response_ids"]],device=model.device)
        student = build_inputs(proc, model.device, rgb, question(sample,"student"))
        teacher = build_inputs(proc, model.device, rgb, question(sample,"teacher"))
        set_adapter_mode(adapters,False)
        t = token_log_distributions(model,teacher,response).double()
        s0 = token_log_distributions(model,student,response).double()
        set_adapter_mode(adapters,True)
        s1 = token_log_distributions(model,student,response).double()
        before = reverse_kl(s0.log_softmax(-1),t.log_softmax(-1))
        after = reverse_kl(s1.log_softmax(-1),t.log_softmax(-1))
        if not (torch.isfinite(before).all() and torch.isfinite(after).all()):
            raise ValueError(path)
        rows.append(dict(image=path,count=response.numel(),base_kl_sum=before.sum().item(),
                         lora_kl_sum=after.sum().item(),max_logp_change=(s0-s1).abs().max().item()))
    if examples:
        raise ValueError("Missing training rollouts")
    with (run/"replay.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    n=sum(r["count"] for r in rows)
    summary=dict(tokens=n,base=sum(r["base_kl_sum"] for r in rows)/n,
                 lora=sum(r["lora_kl_sum"] for r in rows)/n,
                 lower=sum(r["lora_kl_sum"]<r["base_kl_sum"] for r in rows),
                 changed=sum(r["max_logp_change"]>0 for r in rows))
    save_json(run/"replay.json",summary)
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    replay(parser.parse_args().run)
