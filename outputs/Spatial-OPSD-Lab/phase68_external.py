"""Locked-checkpoint evaluation. No parameter selection using these scores."""
import argparse
import csv
import io
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig
from blink_depth import DEFAULT, SHA256, SUFFIX, load_data, predict, reverse_lines
from eval_nyu_opsd import nyu_choice
from phase65_train import (DATA,adapter_parameters,attach_adapters,fingerprint,load_base,read_split,save_json,set_adapter_mode)
from phase67_gate import read,sha
from phase68_report import LABEL, validate
from train_nyu_opsd import question,reload_adapter


def items():
    pilot=DATA.parent/"nyu-pilot"
    scenes={r["scene"] for r in read(DATA/"manifest.json")["examples"]}
    test={r["image"]:r for r in read(pilot/"manifest.json")["examples"] if r["split"]=="eval"}
    if len(test)!=16 or len(scenes)!=160 or scenes & {r["scene"] for r in test.values()}:
        raise ValueError("NYU overlap")
    for sample in read_split("eval",pilot):
        path,=sample["images"]
        r=test.pop(path)
        q=question(sample,"student")
        if "Kinect" in q:
            raise ValueError("Unexpected privileged input")
        yield "nyu",r["id"],(pilot/path).read_bytes(),q,r["answer"]
    if test:
        raise ValueError("Missing NYU test images")
    blink=load_data(DEFAULT)
    for mode in ("blink","blink_ba"):
        for r in blink:
            q=r["prompt"] if mode=="blink" else reverse_lines(r["prompt"])
            yield mode,r["idx"],r["image_1"]["bytes"],q+SUFFIX,r["answer"][1]


def summarize(rows):
    scores={}
    for arm in LABEL:
        by_group={g:{r["id"]:r for r in rows if r["group"]==g and r["arm"]==arm} for g in ("nyu","blink","blink_ba")}
        if [len(v) for v in by_group.values()]!=[16,124,124] or by_group["blink"].keys()!=by_group["blink_ba"].keys():
            raise ValueError("Incomplete external evaluation")
        correct={g:{i for i,r in v.items() if r["gold"]==r["choice"]} for g,v in by_group.items()}
        correct["both"]=correct["blink"] & correct["blink_ba"]
        if arm=="base":
            baseline=correct
        scores[arm]={g:dict(correct=len(v),gained=sorted(v-baseline[g]),lost=sorted(baseline[g]-v))
                     for g,v in correct.items()}
        scores[arm]["unparsed"]=sum(not r["choice"] for d in by_group.values() for r in d.values())
    return scores


@torch.inference_mode()
def run(out):
    train,_=validate(out)
    tasks=list(items())
    cfg=read(out/"ordinary/config.json")
    torch.manual_seed(cfg["seed"])
    model,proc=load_base(Path(cfg["model"]))
    adapters=attach_adapters(model,**cfg["lora"])
    params=adapter_parameters(adapters)
    if fingerprint(params)!=cfg["initial_sha256"]:
        raise ValueError("Base mismatch")
    ids=[proc.tokenizer.encode(c,add_special_tokens=False)[0] for c in "AB"]
    config=GenerationConfig(do_sample=False,max_new_tokens=12,output_logits=True,return_dict_in_generate=True,
                            eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    dest=out/"external"
    dest.mkdir(exist_ok=False)
    save_json(dest/"protocol.json",dict(blink_sha256=SHA256,script_sha256=sha(Path(__file__)),
              adapters={k:r["final_sha256"] for k,r in train.items()},n=len(tasks)))
    rows=[]
    with (dest/"scores.csv").open("x",encoding="utf-8-sig",newline="") as f:
        for arm in LABEL:
            if arm!="base":
                reload_adapter(adapters,out/arm/"adapter.safetensors")
                if fingerprint(params)!=train[arm]["final_sha256"]:
                    raise ValueError("Adapter mismatch")
            set_adapter_mode(adapters,arm!="base")
            for i,(g,sid,image,prompt,gold) in enumerate(tasks,1):
                rgb=Image.open(io.BytesIO(image)).convert("RGB")
                pred=predict(model,proc,config,rgb,prompt,ids)
                if g=="nyu":
                    pred["choice"]=nyu_choice(pred["raw"])
                row=dict(arm=arm,group=g,id=sid,gold=gold,**pred)
                if not rows:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
                if i%40==0 or i in (16,140,264):
                    f.flush()
                    print(arm,i,flush=True)
    scores=summarize(rows)
    save_json(dest/"summary.json",scores)
    print(scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out.resolve())
