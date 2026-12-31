"""Exploratory prompt intervention on development data only. No answer in the prompt."""
import csv
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig

from blink_depth import predict
from eval_nyu_opsd import nyu_choice
from nyu_dev_compare import DATA128, RUNS, audit
from nyu_token_probe import probe_conditions, swap_options
from train_nyu_opsd import load_base, read_split, save_json

RULE = ("\nUse these measurements to compare the two objects. The smaller depth is closer "
        "to the camera. Match that object's name to its option letter. Reply with only A or B.")


@torch.inference_mode()
def main():
    dev,configs = audit()
    out = RUNS/"nyu-dev-compare-01"
    with (out/"dev.csv").open(encoding="utf-8-sig") as f:
        prior={r["id"]:r["choice"] for r in csv.DictReader(f) if r["model"]=="teacher"}
    model,proc=load_base(Path(configs["expanded"]["model"]))
    ids=[proc.tokenizer.encode(c,add_special_tokens=False)[0] for c in "AB"]
    config=GenerationConfig(do_sample=False,max_new_tokens=12,output_logits=True,return_dict_in_generate=True,
                            eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    rows=[]
    with (out/"teacher-check.csv").open("x",encoding="utf-8-sig",newline="") as f:
        for sample in read_split("dev",DATA128):
            path,=sample["images"]
            r=dev[path]
            rgb=Image.open(DATA128/path).convert("RGB")
            row=dict(id=r["id"],gold=r["answer"],old=prior[r["id"]])
            for mode,_,text in probe_conditions(sample,r,rgb,True):
                if mode not in ("privileged","wrong"):
                    continue
                tests = {"rule":text+RULE} if mode=="privileged" else {"wrong_rule":text+RULE}
                if mode=="privileged":
                    flipped=swap_options(text,r)
                    tests.update(old_swap=flipped,rule_swap=flipped+RULE)
                for name,prompt in tests.items():
                    pred=predict(model,proc,config,rgb,prompt,ids)
                    choice=nyu_choice(pred["raw"])
                    row[name+"_raw"]=pred["raw"]
                    # 交换选项的预测映射回原物体对应的字母。
                    row[name]={"A":"B","B":"A","":""}[choice] if name.endswith("swap") else choice
            if not rows:
                writer=csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows)%8==0:
                f.flush()
                print(len(rows),flush=True)
    summary={"instruction":RULE,"n":len(rows)}
    for key in ("old","rule","old_swap","rule_swap","wrong_rule"):
        summary[key]=dict(correct=sum(r[key]==r["gold"] for r in rows),invalid=sum(not r[key] for r in rows))
    for key in ("old","rule"):
        summary[key]["both"]=sum(r[key]==r["gold"]==r[key+"_swap"] for r in rows)
    save_json(out/"teacher-check.json",summary)
    print(summary)


if __name__=="__main__":
    main()
