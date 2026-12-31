"""Exploratory BLINK trajectory. Never choose weights with these scores."""
import argparse
import csv
import io
import time
import torch
from pathlib import Path
from PIL import Image
from transformers import GenerationConfig
from phase86_eval import (SOURCE, read, sha, load_base, attach_adapters, set_adapter_mode, adapter_parameters,
                          fingerprint, reload_adapter, save_json, load_data, DEFAULT, reverse_lines, SUFFIX, predict)
from phase87_lock import require, ORDERS, INPUT


@torch.inference_mode()
def run(out):
    start = time.monotonic()
    ref = read(INPUT/"protocol.json")
    cfg = read(SOURCE/"step512/config.json")
    weights = read(SOURCE/"eval/verified.json")["weights"]
    require(weights["step512"]==ref["step512"] and ref["blink_sha256"]==sha(DEFAULT),"Inputs changed")
    blink = load_data(DEFAULT)
    torch.manual_seed(cfg["seed"])
    model,proc = load_base(Path(cfg["model"]))
    adapters = attach_adapters(model,**cfg["lora"])
    model.requires_grad_(False)
    model.eval()
    set_adapter_mode(adapters,True)
    config = GenerationConfig(do_sample=False,max_new_tokens=12,output_logits=True,return_dict_in_generate=True,
              eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    out.mkdir(exist_ok=False)
    with (out/"scores.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = None
        for step in ("step32","step128","step256"):
            reload_adapter(adapters,SOURCE/step/"adapter.safetensors")
            require(fingerprint(adapter_parameters(adapters))==weights[step],step)
            cache = {}
            for i,item in enumerate(blink,1):
                rgb = Image.open(io.BytesIO(item["image_1"]["bytes"])).convert("RGB")
                for o in ORDERS:
                    q = (item["prompt"] if o=="orig" else reverse_lines(item["prompt"]))+SUFFIX
                    key = rgb.size,q
                    if key not in cache:
                        cache[key] = predict(model,proc,config,Image.new("RGB",rgb.size,(128,)*3),q,[32,33])
                    row = dict(arm=step,group="blink",id=item["idx"],order=o,gold=item["answer"][1],A="A",B="B")
                    for view,pred in (("rgb",predict(model,proc,config,rgb,q,[32,33])),("gray",cache[key])):
                        row.update({view+"_"+k:v for k,v in pred.items()})
                    if writer is None:
                        writer = csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                if i%32==0 or i==124:
                    f.flush()
                    print(step,i,round(time.monotonic()-start,1))
            require(fingerprint(adapter_parameters(adapters))==weights[step],"Weights changed")
    save_json(out/"verified.json",dict(weights=weights,scores_sha256=sha(out/"scores.csv"),script_sha256=sha(Path(__file__)),
        blink_sha256=ref["blink_sha256"],seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
