"""Cross-evaluate both checkpoints in both formats without reading answer labels."""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig

from phase65_train import (DATA, LIMIT, MODES, ORDERS, adapter_parameters, attach_adapters,
                           build_inputs, digest, fingerprint, load_base, questions,
                           read_split, save_json, set_adapter_mode)
from train_nyu_opsd import reload_adapter, reverse_kl

DIAGNOSTICS = {"nyu-0036", "nyu-1162", "nyu-0355"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.no_grad()
def predict(model, proc, inputs):
    config = GenerationConfig(do_sample=False, max_new_tokens=LIMIT, use_cache=True,
                              pad_token_id=model.generation_config.pad_token_id,
                              eos_token_id=model.generation_config.eos_token_id,
                              return_dict_in_generate=True, output_logits=True)
    result = model.generate(**inputs, generation_config=config)
    ids = result.sequences[0, inputs["input_ids"].shape[1]:].tolist()
    eos = config.eos_token_id
    ended = ids[-1] in (eos if isinstance(eos,list) else [eos])
    if ended:
        ids.pop()
    lp = result.logits[0][0].double().log_softmax(-1)
    if not ids or ids[0] != lp.argmax().item() or not torch.isfinite(lp).all():
        raise ValueError("Invalid greedy answer")
    return dict(text=proc.tokenizer.decode(ids,skip_special_tokens=True),ids=ids,eos=ended), lp


@torch.no_grad()
def evaluate(out):
    cfg = read(out/"letter/config.json")
    if dict(cfg,mode="plain") != read(out/"plain/config.json"):
        raise ValueError("Inconsistent experimental conditions")
    if cfg["train_sha256"] != digest(DATA/"train.jsonl"):
        raise ValueError("Training split changed")
    train = read_split("train", DATA)
    dev = read_split("dev", DATA)
    diag = [s for s in train if Path(s["images"][0]).stem in DIAGNOSTICS]
    if len(dev)!=32 or len(diag)!=3 or {x["images"][0] for x in train} & {x["images"][0] for x in dev}:
        raise ValueError("Invalid split")
    torch.manual_seed(cfg["seed"])
    model,proc = load_base(Path(cfg["model"]))
    adapters = attach_adapters(model,**cfg["lora"])
    params = adapter_parameters(adapters)
    if fingerprint(params) != cfg["initial_sha256"]:
        raise ValueError("Initialization differs")
    teacher, base = {}, {}
    start = time.perf_counter()
    dest = out/"eval"
    dest.mkdir(exist_ok=False)
    for arm in ("base", *MODES):
        if arm != "base":
            reload_adapter(adapters,out/arm/"adapter.safetensors")
            if fingerprint(params) != read(out/arm/"summary.json")["final_sha256"]:
                raise ValueError("Checkpoint fingerprint mismatch")
        set_adapter_mode(adapters, arm!="base")
        with (dest/(arm+".jsonl")).open("x",encoding="utf-8") as f:
            for i,sample in enumerate(diag+dev,1):
                image, = sample["images"]
                sid = Path(image).stem
                rgb = Image.open(DATA/image).convert("RGB")
                for mode in MODES:
                    texts = questions(sample, mode)
                    for order,(s,t) in zip(("orig","swap"), ORDERS, strict=True):
                        key = (sid,mode,order)
                        if arm == "base":
                            tin = build_inputs(proc,model.device,rgb,texts[t])
                            teacher[key] = model(**tin,use_cache=False,logits_to_keep=1).logits[0,-1].double().log_softmax(-1).cpu()
                        inp = build_inputs(proc,model.device,rgb,texts[s])
                        pred,lp = predict(model,proc,inp)
                        if arm == "base":
                            base[key] = lp.cpu()
                        kl = reverse_kl(lp,teacher[key].to(lp.device)).item()
                        change = (lp.exp()-base[key].to(lp.device).exp()).abs().sum().item()/2
                        row = dict(id=sid, split="train_diag" if sid in DIAGNOSTICS else "dev",
                                   mode=mode,order=order,arm=arm,kl=kl,tv=change,
                                   p_first=lp[pred["ids"][0]].exp().item(),**pred)
                        f.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+"\n")
                f.flush()
                if i in (3,11,19,27,35):
                    print(arm,i,round(time.perf_counter()-start,1),flush=True)
    save_json(dest/"verified.json",dict(seconds=time.perf_counter()-start,dev_sha256=digest(DATA/"dev.jsonl"),
              eval_sha256=digest(Path(__file__)), checkpoints_verified=True, diagnostics=sorted(DIAGNOSTICS)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    evaluate(parser.parse_args().out.resolve())
