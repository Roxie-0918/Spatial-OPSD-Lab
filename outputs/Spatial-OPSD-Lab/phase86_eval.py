"""Phase 8.6. Paired greedy inference, no optimizer or checkpoint selection."""
import argparse
import csv
import io
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig
from blink_depth import DEFAULT, SHA256, SUFFIX, load_data, predict, reverse_lines
from eval_nyu_opsd import nyu_choice
from nyu_token_probe import swap_options
from phase65_train import (DATA, adapter_parameters, attach_adapters, fingerprint,
                           load_base, read_split, save_json, set_adapter_mode)
from phase67_gate import read, sha
from train_nyu_opsd import question, reload_adapter

SOURCE = DATA.parent / "phase85-01"
LOCK = "6c139a1a85b245829ae9619c5015701f5aa022487896483e7ce5b2a2a2312e09"


def tasks():
    scenes = {r["scene"] for r in read(DATA/"manifest.json")["examples"]}
    if len(scenes) != 160:
        raise ValueError("Unexpected number of train/dev scenes")
    for g, path, split, n in (("nyu", DATA.parent/"nyu-pilot", "eval", 16), ("dev", DATA, "dev", 32)):
        meta = {r["image"]: r for r in read(path/"manifest.json")["examples"] if r["split"] == split}
        selected = {r["scene"] for r in meta.values()}
        if len(meta) != n or len(selected) != n or (g == "nyu" and scenes & selected):
            raise ValueError("NYU split overlap or wrong size")
        for sample in read_split(split, path):
            img, = sample["images"]
            r = meta.pop(img)
            q = question(sample, "student")
            a, b = [o["name"] for o in r["options"]]
            if "Kinect" in q or sample["label"] or f"A. {a}\nB. {b}" not in q:
                raise ValueError(img)
            data = (path/img).read_bytes()
            gold = r["answer"]
            yield g, r["id"], "orig", data, q, gold, a, b
            yield g, r["id"], "swap", data, swap_options(q, r), {"A":"B","B":"A"}[gold], b, a
        if meta:
            raise ValueError("Missing NYU examples")
    for r in load_data(DEFAULT):
        for order in ("orig", "swap"):
            q = r["prompt"] if order == "orig" else reverse_lines(r["prompt"])
            yield "blink", r["idx"], order, r["image_1"]["bytes"], q+SUFFIX, r["answer"][1], "A", "B"


@torch.inference_mode()
def run(out):
    t0 = time.monotonic()
    step = SOURCE/"step512"
    cfg = read(step/"config.json")
    if (read(step/"summary.json")["final_sha256"] != LOCK or
            read(SOURCE/"eval/verified.json")["weights"]["step512"] != LOCK or
            sha(DATA/"train.jsonl") != cfg["train_sha256"]):
        raise ValueError("Checkpoint or data mismatch")
    rows = list(tasks())
    torch.manual_seed(cfg["seed"])
    model, proc = load_base(Path(cfg["model"]))
    adapters = attach_adapters(model, **cfg["lora"])
    params = adapter_parameters(adapters)
    if fingerprint(params) != cfg["initial_sha256"]:
        raise ValueError("LoRA initialization mismatch")
    reload_adapter(adapters, step/"adapter.safetensors")
    model.requires_grad_(False)
    model.eval()
    if fingerprint(params) != LOCK:
        raise ValueError("Adapter mismatch")
    ids = [proc.tokenizer.encode(c, add_special_tokens=False) for c in "AB"]
    if ids != [[32],[33]]:
        raise ValueError(ids)
    config = GenerationConfig(do_sample=False, max_new_tokens=12, output_logits=True, return_dict_in_generate=True,
                              eos_token_id=model.generation_config.eos_token_id, pad_token_id=model.generation_config.pad_token_id)
    out.mkdir(exist_ok=False)
    save_json(out/"protocol.json", dict(step512=LOCK, seed=cfg["seed"], model=Path(cfg["model"]).name,
        blink_sha256=SHA256, script_sha256=sha(Path(__file__)), gray=128, max_new_tokens=12,
        nyu_eval=sha(DATA.parent/"nyu-pilot/eval.jsonl"), nyu_dev=sha(DATA/"dev.jsonl"), n=len(rows)))
    with (out/"scores.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = None
        for arm in ("base", "step512"):
            set_adapter_mode(adapters, arm == "step512")
            cache = {}
            for i, (g, sid, order, data, q, gold, a, b) in enumerate(rows, 1):
                rgb = Image.open(io.BytesIO(data)).convert("RGB")
                row = dict(arm=arm, group=g, id=sid, order=order, gold=gold, A=a, B=b)
                key = rgb.size, q
                if key not in cache:
                    cache[key] = predict(model, proc, config, Image.new("RGB", rgb.size, (128,)*3), q, [32,33])
                for view, pred in (("rgb", predict(model, proc, config, rgb, q, [32,33])), ("gray", cache[key])):
                    row.update({view+"_"+k:v for k,v in pred.items()})
                    if g != "blink":
                        row[view+"_choice"] = nyu_choice(pred["raw"])
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                if i % 32 == 0 or i == len(rows):
                    print(arm, i, len(rows), round(time.monotonic()-t0, 1))
    if fingerprint(params) != LOCK:
        raise ValueError("Weight drift")
    save_json(out/"verified.json", dict(step512=LOCK, scores_sha256=sha(out/"scores.csv"),
              seconds=time.monotonic()-t0, rows=len(rows)*2, peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
