"""Evaluate the two fixed adapters under the same original, swapped and gray inputs as 6.6."""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from phase65_eval import predict
from phase65_train import (ORDERS, adapter_parameters, attach_adapters, build_inputs,
                           fingerprint, load_base, questions, read_split, save_json,
                           set_adapter_mode)
from phase66_eval import letter_stats
from phase67_gate import ARMS, BASE, DATA, read, sha
from train_nyu_opsd import reload_adapter, reverse_kl


@torch.no_grad()
def evaluate(out, arms=ARMS):
    cfg=read(out/arms[0]/"config.json")
    ref=read(BASE/"eval/verified.json")
    if (cfg["train_sha256"]!=sha(DATA/"train.jsonl") or ref["dev_sha256"]!=sha(DATA/"dev.jsonl")
            or ref["epochs"]["0"]!=cfg["initial_sha256"]):
        raise ValueError("Reference changed")
    torch.manual_seed(cfg["seed"])
    model,proc=load_base(Path(cfg["model"]))
    adapters=attach_adapters(model,**cfg["lora"])
    params=adapter_parameters(adapters)
    if fingerprint(params)!=cfg["initial_sha256"]:
        raise ValueError("Initialization differs")
    ids=[]
    for ch in "AB":
        idx,=proc.tokenizer.encode(ch,add_special_tokens=False)
        ids.append(idx)
    if ids!=ref["ids"]:
        raise ValueError("Letter tokenizer changed")

    def first(image,question):
        inputs=build_inputs(proc,model.device,image,question)
        return model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1].double().log_softmax(-1)

    start=time.perf_counter()
    dest=out/"eval"
    dest.mkdir(exist_ok=False)
    teachers={}
    fingerprints={}
    for arm in arms:
        reload_adapter(adapters,out/arm/"adapter.safetensors")
        fingerprints[arm]=fingerprint(params)
        if fingerprints[arm]!=read(out/arm/"summary.json")["final_sha256"]:
            raise ValueError("Reload mismatch")
        set_adapter_mode(adapters,True)
        gray={}
        with (dest/(arm+".jsonl")).open("x",encoding="utf-8") as f:
            for split in ("dev","train"):
                for i,sample in enumerate(read_split(split,DATA),1):
                    path,=sample["images"]
                    sid=Path(path).stem
                    rgb=Image.open(DATA/path).convert("RGB")
                    texts=questions(sample,"letter")
                    for order,(s,t) in zip(("orig","swap"),ORDERS,strict=True):
                        key=sid,order
                        if key not in teachers:
                            set_adapter_mode(adapters,False)
                            teachers[key]=first(rgb,texts[t]).cpu()
                            set_adapter_mode(adapters,True)
                        target=teachers[key].to(model.device)
                        gkey=rgb.size,texts[s]
                        if gkey not in gray:
                            img=Image.new("RGB",rgb.size,tuple(ref["gray_rgb"]))
                            gray[gkey]=letter_stats(first(img,texts[s]),ids)
                        answer,lp=predict(model,proc,build_inputs(proc,model.device,rgb,texts[s]))
                        row=dict(split=split,id=sid,order=order,arm=arm,kl=reverse_kl(lp,target).item(),
                                 rgb=letter_stats(lp,ids),gray=gray[gkey],teacher=letter_stats(target,ids),**answer)
                        f.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+"\n")
                    if i%32==0:
                        f.flush()
                        print(arm,split,i,round(time.perf_counter()-start,1),flush=True)
    save_json(dest/"verified.json",dict(weights=fingerprints,dev_sha256=ref["dev_sha256"],
              script_sha256=sha(Path(__file__)),seconds=time.perf_counter()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    evaluate(parser.parse_args().out.resolve())
