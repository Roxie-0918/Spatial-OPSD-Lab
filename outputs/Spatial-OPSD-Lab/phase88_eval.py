"""Inference on 64 untouched NYU scenes and independent opposite-answer pairs."""
import argparse
import csv
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig
from phase86_eval import (LOCK, SOURCE, read_split, question, swap_options, nyu_choice, attach_adapters,
                          load_base, set_adapter_mode, adapter_parameters, fingerprint, reload_adapter)
from phase87_lock import LAB, OUT, verify, read, require, sha, ARMS, ORDERS, json

ROOT = LAB/"runs/nyu-88"


def tasks():
    meta = read(ROOT/"manifest.json")
    require(meta["lock_sha256"]==sha(OUT/"lock.json"),"Data protocol mismatch")
    used = {r["scene"] for name in ("nyu-pilot","nyu-128")
            for r in read(LAB/"runs"/name/"manifest.json")["examples"]}
    items = {r["image"]:r for r in meta["examples"]}
    require(len(items)==len(meta["examples"])==meta["fresh"]+meta["contrast"],"Wrong count")
    for split in ("eval","contrast"):
        for sample in read_split(split,ROOT):
            path, = sample["images"]
            r = items.pop(path)
            require(r["split"]==split and r["scene"] not in used and not sample["label"],path)
            used.add(r["scene"])
            require(sha(ROOT/path)==r["image_sha256"],"Image changed")
            a,b = r["options"]
            q = question(sample,"student")
            require("Kinect" not in q and f"A. {a['name']}\nB. {b['name']}" in q, path)
            gold = "A" if a["depth_m"]<b["depth_m"] else "B"
            require(gold==r["answer"],"Depth/label disagreement")
            for o in ORDERS:
                row = dict(group="new" if split=="eval" else split,id=r["id"],order=o,pair=r.get("pair",""),
                           image_sha256=r["image_sha256"],gold=gold,A=a["name"],B=b["name"])
                yield row,ROOT/path,q
                if o=="orig":
                    a,b = b,a
                    gold = "B" if gold=="A" else "A"
                    q = swap_options(q,r)
    require(not items,"Missing samples")


@torch.inference_mode()
def run(out):
    t0 = time.monotonic()
    lock = verify()
    require(lock["adapter"]==LOCK and not out.exists(),"Checkpoint or directory")
    data = list(tasks())
    cfg = read(SOURCE/"step512/config.json")
    torch.manual_seed(cfg["seed"])
    model,proc = load_base(Path(cfg["model"]))
    adapters = attach_adapters(model,**cfg["lora"])
    reload_adapter(adapters,SOURCE/"step512/adapter.safetensors")
    model.requires_grad_(False)
    model.eval()
    require(fingerprint(adapter_parameters(adapters))==LOCK,"Weights mismatch")
    ids = [32,33,4346,5349]
    require([proc.tokenizer.decode([i]) for i in ids]==["A","B","(A","(B"],"Tokenization changed")
    config = GenerationConfig(do_sample=False,max_new_tokens=12,output_logits=True,return_dict_in_generate=True,
             eos_token_id=model.generation_config.eos_token_id,pad_token_id=model.generation_config.pad_token_id)

    def infer(img,q):
        chat = [{"role":"user","content":[{"type":"image"},{"type":"text","text":q}]}]
        text = proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        batch = proc(text=[text],images=[img],return_tensors="pt").to(model.device)
        res = model.generate(**batch,generation_config=config)
        seq = res.sequences[0,batch.input_ids.shape[1]:]
        raw = proc.tokenizer.decode(seq.tolist(),skip_special_tokens=True).strip()
        lp = res.logits[0][0].double().log_softmax(-1)[ids].tolist()
        return dict(raw=raw,first=int(seq[0]),choice=nyu_choice(raw),logp_A=lp[0],logp_B=lp[1],
                    **{str(i):v for i,v in zip(ids,lp)})

    out.mkdir()
    with (out/"scores.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = None
        for arm in ARMS:
            set_adapter_mode(adapters,arm!="base")
            cache = {}
            for i,(info,path,q) in enumerate(data,1):
                rgb = Image.open(path).convert("RGB")
                key = (rgb.size,q)
                if key not in cache:
                    cache[key] = infer(Image.new("RGB",rgb.size,(128,)*3),q)
                row = dict(arm=arm,**info)
                for v,pred in (("rgb",infer(rgb,q)),("gray",cache[key])):
                    row.update({v+"_"+k:x for k,x in pred.items()})
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                if i%32==0 or i==len(data):
                    print(arm,i,len(data),round(time.monotonic()-t0,1))
    require(fingerprint(adapter_parameters(adapters))==LOCK,"Model changed")
    meta = read(ROOT/"manifest.json")
    result = dict(step512=LOCK,lock_sha256=sha(OUT/"lock.json"),scores_sha256=sha(out/"scores.csv"),
                  script_sha256=sha(Path(__file__)),prepare_sha256=meta["prepare_sha256"],manifest_sha256=sha(ROOT/"manifest.json"),
                  fresh=meta["fresh"],contrast=meta["contrast"],excluded=meta["excluded"],
                  seconds=time.monotonic()-t0,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    (out/"verified.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
