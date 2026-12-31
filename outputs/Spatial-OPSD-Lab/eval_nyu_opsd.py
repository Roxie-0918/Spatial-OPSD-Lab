"""Evaluate a saved NYU LoRA on RGB-only NYU holdout and BLINK with matched prompts."""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig

from blink_depth import DEFAULT, SUFFIX, load_data, predict, reverse_lines
from train_nyu_opsd import ROOT, DATA, load_base, question, read_split, run_data, save_json
from train_opsd_smoke import attach_adapters, reload_adapter, set_adapter_mode


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def nyu_choice(raw):
    match = re.match(r"^(?:answer\s*:\s*)?\(?([AB])(?=\s|[.、):]|$)", raw, re.I)
    return match.group(1).upper() if match else ""


def tasks(run):
    meta = read(DATA/"manifest.json")["examples"]
    source = run_data(run,read(run/"config.json"))
    trained = [r for r in read(source/"manifest.json")["examples"] if r["split"]=="train"]
    train = {item["image"] for item in read(run/"rollouts.json")}
    test = {r["image"]:r for r in meta if r["split"]=="eval"}
    if (train != {r["image"] for r in trained} or train & test.keys()
            or {r["scene"] for r in trained} & {r["scene"] for r in test.values()}
            or len({r["scene"] for r in meta}) != len(meta) or len(test)!=16):
        raise ValueError("NYU split mismatch")
    for sample in read_split("eval"):
        name, = sample["images"]
        r = test.pop(name)
        q = question(sample,"student")
        if "Kinect" in q:
            raise ValueError("Depth information in evaluation input")
        yield "nyu",r["id"],DATA/name,q,r["answer"],None
    if test:
        raise ValueError("Missing NYU rows")
    blink = load_data(DEFAULT)
    for group,folder in (("blink","blink-depth-val"),("blink_ba","blink-depth-ba")):
        d = ROOT/"runs"/folder
        with (d/"predictions.csv").open(encoding="utf-8-sig",newline="") as f:
            for item,r in zip(blink,csv.DictReader(f),strict=True):
                q = (item["prompt"] if group=="blink" else reverse_lines(item["prompt"])) + SUFFIX
                path = d/"images"/(item["idx"]+".jpg")
                if (r["idx"]!=item["idx"] or r["prompt"]!=q or r["gold"]!=item["answer"][1]
                        or path.read_bytes()!=item["image_1"]["bytes"]):
                    raise ValueError("Changed BLINK data")
                yield group,r["idx"],path,q,r["gold"],r["rgb_choice"]


def compare(rows):
    result = {}
    for group in ("nyu","blink","blink_ba"):
        subset = [r for r in rows if r["group"]==group]
        base = [r["base_choice"]==r["gold"] for r in subset]
        lora = [r["lora_choice"]==r["gold"] for r in subset]
        result[group] = dict(n=len(subset), base=sum(base), lora=sum(lora),
            fixes=sum(y and not x for x,y in zip(base,lora)), harms=sum(x and not y for x,y in zip(base,lora)),
            changed=[r["id"] for r in subset if r["base_choice"]!=r["lora_choice"]],
            base_a=sum(r["base_choice"]=="A" for r in subset),lora_a=sum(r["lora_choice"]=="A" for r in subset),
            invalid_base=sum(not r["base_choice"] for r in subset),invalid_lora=sum(not r["lora_choice"] for r in subset))
    both = {m: {r["id"] for r in rows if r["group"]=="blink" and r[m+"_choice"]==r["gold"]} &
               {r["id"] for r in rows if r["group"]=="blink_ba" and r[m+"_choice"]==r["gold"]}
            for m in ("base","lora")}
    result["both"] = dict(n=result["blink"]["n"],base=len(both["base"]),lora=len(both["lora"]),
                          fixes=len(both["lora"]-both["base"]),harms=len(both["base"]-both["lora"]))
    return result


@torch.inference_mode()
def evaluate(run):
    info = read(run/"config.json")
    run_data(run,info)
    model,proc = load_base(Path(info["model"]))
    adapters = attach_adapters(model, **info["lora"])
    reload_adapter(adapters,run/"adapter.safetensors")
    config = GenerationConfig(do_sample=False,max_new_tokens=12,output_logits=True,return_dict_in_generate=True,
                              eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    ids = [proc.tokenizer.encode(c,add_special_tokens=False)[0] for c in "AB"]
    out = run/time.strftime("eval-%Y%m%d-%H%M%S")
    out.mkdir()
    rows = []
    with (out/"answers.csv").open("x",encoding="utf-8-sig",newline="") as f:
        for group,k,path,q,gold,ref in tasks(run):
            rgb = Image.open(path).convert("RGB")
            row = dict(group=group,id=k,gold=gold,prior_blink=ref)
            for name in ("base","lora"):
                set_adapter_mode(adapters,name=="lora")
                output = predict(model,proc,config,rgb,q,ids)
                if group=="nyu":
                    output["choice"] = nyu_choice(output["raw"])
                for key in ("choice","raw","logp_A","logp_B","first"):
                    row[name+"_"+key]=output[key]
            if not rows:
                writer=csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows)%20==0 or len(rows)==16:
                f.flush()
                print(len(rows),group,flush=True)
    result=compare(rows)
    result["prior_blink_mismatches"]=sum(r["prior_blink"]!=r["base_choice"] for r in rows if r["group"]!="nyu")
    save_json(out/"scores.json",result)
    print(out,result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    evaluate(parser.parse_args().run.resolve(strict=True))
