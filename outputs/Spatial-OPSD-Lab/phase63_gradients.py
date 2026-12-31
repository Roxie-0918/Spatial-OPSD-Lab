"""Measure gradient alignment for two orderings, evaluated at identical weights."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from phase61_probe import DATA
from train_nyu_opsd import (adapter_parameters, attach_adapters, build_inputs, load_base,
                            reload_adapter, reverse_kl, save_json, set_adapter_mode)


def gradients(root):
    cfg=json.loads((root/"single/config.json").read_text(encoding="utf-8"))
    torch.manual_seed(cfg["seed"])
    model,proc=load_base(Path(cfg["model"]))
    adapters=attach_adapters(model,**cfg["lora"])
    params=list(adapter_parameters(adapters).values())
    if hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in params)).hexdigest()!=cfg["initial_sha256"]:
        raise ValueError("Initial tensors differ")
    rgb=Image.open(DATA/cfg["image"]).convert("RGB")
    inputs={k:build_inputs(proc,model.device,rgb,prompt) for k,prompt in cfg["prompts"].items()}

    def score(name):
        logits=model(**inputs[name],use_cache=False,logits_to_keep=1).logits[0,-1]
        return logits.float().log_softmax(-1)

    set_adapter_mode(adapters,False)
    with torch.no_grad():
        teachers=[score("teacher"),score("both")]
    set_adapter_mode(adapters,True)
    results={}
    checkpoints=["base","single","paired"]
    if (root/"swapped/adapter.safetensors").is_file():
        checkpoints.insert(2,"swapped")
    for checkpoint in checkpoints:
        if checkpoint!="base":
            reload_adapter(adapters,root/checkpoint/"adapter.safetensors")
        vectors=[]
        for name,t in zip(("student","student_swap"),teachers):
            loss=reverse_kl(score(name),t)
            grads=torch.autograd.grad(loss,params)
            vectors.append(torch.cat([g.flatten() for g in grads]).double())
        a,b=vectors
        if not all(torch.isfinite(v).all() and v.norm()>0 for v in vectors):
            raise ValueError("Invalid gradient")
        results[checkpoint]=dict(original_norm=a.norm().item(),swapped_norm=b.norm().item(),
                                 cosine=torch.nn.functional.cosine_similarity(a,b,dim=0).item())
    save_json(root/"gradients.json",results)
    print(results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    gradients(parser.parse_args().root.resolve())
