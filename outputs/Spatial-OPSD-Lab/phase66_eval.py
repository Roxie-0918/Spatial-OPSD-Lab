"""Score fixed checkpoints on NYU RGB and paired gray prompts without gold labels."""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from phase65_eval import predict
from phase65_train import (DATA, ORDERS, adapter_parameters, attach_adapters, build_inputs,
                           digest, fingerprint, load_base, questions, read_split, save_json,
                           set_adapter_mode)
from phase66_train import read
from train_nyu_opsd import reload_adapter, reverse_kl


def letter_stats(lp, ids):
    a,b=lp[ids].tolist()
    return dict(pa=lp[ids].softmax(-1)[0].item(),mass=lp[ids].exp().sum().item(),
                tie=a==b,choice="AB"[int(b>a)],top=lp.argmax().item())


@torch.no_grad()
def evaluate(out):
    cfg=read(out/"config.json")
    if cfg["train_sha256"]!=digest(DATA/"train.jsonl"):
        raise ValueError("Unexpected training split")
    splits={s:read_split(s,DATA) for s in ("dev","train")}
    if [len(v) for v in splits.values()]!=[32,128] or len({
            r["images"][0] for group in splits.values() for r in group})!=160:
        raise ValueError("Expected 160 unique frames")
    torch.manual_seed(cfg["seed"])
    model,proc=load_base(Path(cfg["model"]))
    adapters=attach_adapters(model,**cfg["lora"])
    params=adapter_parameters(adapters)
    if fingerprint(params)!=cfg["initial_sha256"]:
        raise ValueError("Initial LoRA weights changed")
    ids=[]
    for letter in "AB":
        idx,=proc.tokenizer.encode(letter,add_special_tokens=False)
        ids.append(idx)
    def first(inputs):
        return model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1].double().log_softmax(-1)

    start=time.perf_counter()
    dest=out/"eval"
    dest.mkdir(exist_ok=False)
    teacher={}
    fingerprints={}
    for epoch in (0,1,3,5):
        if epoch:
            run=out/f"epoch{epoch}"
            reload_adapter(adapters,run/"adapter.safetensors")
            if fingerprint(params)!=read(run/"summary.json")["final_sha256"]:
                raise ValueError(f"Reload mismatch at epoch {epoch}")
        fingerprints[epoch]=fingerprint(params)
        set_adapter_mode(adapters,bool(epoch))
        gray_cache={}
        with (dest/f"epoch{epoch}.jsonl").open("x",encoding="utf-8") as f:
            for split,samples in splits.items():
                for i,sample in enumerate(samples,1):
                    path,=sample["images"]
                    sid=Path(path).stem
                    rgb=Image.open(DATA/path).convert("RGB")
                    texts=questions(sample,"letter")
                    for order,(s,t) in zip(("orig","swap"),ORDERS,strict=True):
                        key=sid,order
                        if epoch==0:
                            teacher[key]=first(build_inputs(proc,model.device,rgb,texts[t])).cpu()
                        gray_key=rgb.size,texts[s]
                        if gray_key not in gray_cache:
                            gray=Image.new("RGB",rgb.size,(128,128,128))
                            g=first(build_inputs(proc,model.device,gray,texts[s]))
                            gray_cache[gray_key]=letter_stats(g,ids)
                        ans,lp=predict(model,proc,build_inputs(proc,model.device,rgb,texts[s]))
                        target=teacher[key].to(lp.device)
                        kl=reverse_kl(lp,target).item()
                        row=dict(epoch=epoch,split=split,id=sid,order=order,kl=kl,
                                 rgb=letter_stats(lp,ids),gray=gray_cache[gray_key],
                                 teacher=letter_stats(target,ids),**ans)
                        f.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+"\n")
                    if i%16==0:
                        f.flush()
                        print(epoch,split,i,round(time.perf_counter()-start,1),flush=True)
    save_json(dest/"verified.json",dict(epochs=fingerprints,seconds=time.perf_counter()-start,
              script_sha256=digest(Path(__file__)),dev_sha256=digest(DATA/"dev.jsonl"),ids=ids,
              gray_rgb=[128,128,128], unique_gray_prompts=len(gray_cache)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    evaluate(parser.parse_args().out.resolve())
