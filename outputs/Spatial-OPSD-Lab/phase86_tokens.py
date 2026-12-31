"""Rescore the first generated position for both bare and parenthesized letters."""
import argparse
import csv
import io
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig
from phase86_eval import (SOURCE, LOCK, tasks, read, sha, save_json, attach_adapters, load_base,
                          adapter_parameters, reload_adapter, fingerprint, set_adapter_mode)


@torch.inference_mode()
def run(out):
    cfg = read(SOURCE/"step512/config.json")
    if read(out/"verified.json")["scores_sha256"] != sha(out/"scores.csv"):
        raise ValueError("Changed evaluation")
    with (out/"scores.csv").open(encoding="utf-8-sig", newline="") as f:
        old = list(csv.DictReader(f))
    torch.manual_seed(cfg["seed"])
    model, proc = load_base(Path(cfg["model"]))
    adapters = attach_adapters(model, **cfg["lora"])
    reload_adapter(adapters, SOURCE/"step512/adapter.safetensors")
    model.requires_grad_(False)
    model.eval()
    if fingerprint(adapter_parameters(adapters)) != LOCK:
        raise ValueError("Adapter mismatch")
    ids = [32,33,4346,5349]
    tokens = [proc.tokenizer.decode([i]) for i in ids]
    if tokens != ["A","B","(A","(B"]:
        raise ValueError(tokens)
    config = GenerationConfig(do_sample=False, max_new_tokens=1, output_logits=True, return_dict_in_generate=True,
                            eos_token_id=model.generation_config.eos_token_id, pad_token_id=model.generation_config.pad_token_id)

    def score(image, prompt):
        chat = [{"role":"user", "content":[{"type":"image"}, {"type":"text","text":prompt}]}]
        text = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        batch = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
        result = model.generate(**batch, generation_config=config)
        return result.logits[0][0].double().log_softmax(-1)[ids].tolist(), int(result.sequences[0,-1])

    result = []
    data = list(tasks())
    print("Distinct BLINK prompts per order:", [len({q for g,_,o,_,q,*_ in data if g=="blink" and o==order})
                                               for order in ("orig","swap")])
    for arm in ("base","step512"):
        set_adapter_mode(adapters, arm=="step512")
        cache = {}
        for i,(g,sid,order,raw,q,gold,a,b) in enumerate(data,1):
            rgb = Image.open(io.BytesIO(raw)).convert("RGB")
            src = old[len(result)]
            row = dict(arm=arm, group=g, id=sid, order=order)
            if any(src[k]!=v for k,v in row.items()):
                raise ValueError(row)
            key = rgb.size, q
            if key not in cache:
                cache[key] = score(Image.new("RGB", rgb.size, (128,)*3), q)
            for view, (logp, first) in (("rgb",score(rgb, q)), ("gray",cache[key])):
                if (str(first)!=src[view+"_first"] or
                    any(abs(float(src[view+"_logp_"+c])-v)>1e-6 for c,v in zip("AB", logp[:2]))):
                    raise ValueError(("First position mismatch", row, view, first, logp, src))
                row.update({view+"_"+str(j):v for j,v in zip(ids,logp)})
            result.append(row)
            if i%100==0:
                print(arm,i)
    with (out/"tokens.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    save_json(out/"tokens_verified.json", dict(sha256=sha(out/"tokens.csv"), script_sha256=sha(Path(__file__)),
        ids=dict(zip(tokens,ids)), rows=len(result), blink_prompts=len({q for g,_,_,_,q,*_ in data if g=="blink"})))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    run(ap.parse_args().out)
