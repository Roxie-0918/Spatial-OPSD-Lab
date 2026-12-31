"""Exploratory test: hold the board and goal fixed, commute the two orthogonal moves."""
from pathlib import Path
import csv
import re
from PIL import Image
from transformers import GenerationConfig
import torch
from phase9_report import OUT,TRAIN,read,sha,require,LAB
from phase9_data import image_sha
from phase9_infer import predict,SOURCE
from phase9_route import transform, load_base, attach_adapters, adapter_parameters, fingerprint, reload_adapter, set_adapter_mode


def reverse(q):
    a,b = re.findall(r"cell (up|down|left|right)\b",q)
    other = q.replace("cell "+a+", then one cell "+b,"cell "+b+", then one cell "+a)
    require(q!=other and transform(q)[0]==transform(other)[0],"Target changed")
    return other


@torch.inference_mode()
def main():
    plan = read(TRAIN/"plan.json")
    torch.manual_seed(plan["seed"])
    model,proc = load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side = "left"
    adapters = attach_adapters(model,**plan["lora"])
    model.requires_grad_(False)
    model.eval()
    cfg = GenerationConfig(do_sample=False,max_new_tokens=plan["max_tokens"],
          eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)
    examples = []
    for r in read(TRAIN/"split.json")["eval"]:
        img = Image.open(OUT/"grids"/(r["id"]+".png")).convert("RGB")
        require(image_sha(img)==r["image_sha256"],r["id"])
        examples.append((r["id"],img,reverse(r["route"])))
    dest = OUT/"order.csv"
    with dest.open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","id","reversed_prompt","response"])
        for seed in ("base","913","916","917"):
            if seed!="base":
                d = TRAIN if seed=="913" else LAB/"runs"/("phase9-route-"+seed)
                reload_adapter(adapters,d/"adapter.safetensors")
                require(fingerprint(adapter_parameters(adapters))==read(d/"train.json")["weights"],seed)
            set_adapter_mode(adapters,seed!="base")
            for i in range(0,len(examples),4):
                part = examples[i:i+4]
                raw = predict(model,proc,cfg,[(img,q) for _,img,q in part])
                for (key,_,q),response in zip(part,raw,strict=True):
                    w.writerow([seed,key,q,response])
            f.flush()
            print("order",seed)
    (OUT/"order.sha256").write_text(sha(dest)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
