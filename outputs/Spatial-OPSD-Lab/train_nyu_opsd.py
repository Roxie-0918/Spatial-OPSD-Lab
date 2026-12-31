"""One local NYU epoch. No evaluation labels or BLINK inputs in the training path."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import transformers
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from sequence_probe import build_inputs, generate_response
from train_opsd_pilot import optimize_batch, teacher_score
from train_opsd_smoke import (attach_adapters, adapter_parameters, reload_adapter,
                              set_adapter_mode, token_log_distributions, reverse_kl)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runs/nyu-pilot"
LORA = dict(rank=8, alpha=16, last_layers=4)


def read_split(split, data=DATA):
    return [json.loads(s) for s in (data / (split+".jsonl")).read_text(encoding="utf-8").splitlines()]


def run_data(run, config):
    data = (run/config["data_relative"]).resolve() if "data_relative" in config else DATA
    if hashlib.sha256((data/"train.jsonl").read_bytes()).hexdigest() != config["train_sha256"]:
        raise ValueError("Training data differs from run configuration")
    return data


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_base(path):
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}).eval()
    model.requires_grad_(False)
    return model, proc


def question(sample, field):
    msg, = sample[field+"_messages"]
    return msg["content"].removeprefix("<image>\n")


@torch.no_grad()
def rollout_batch(samples, model, proc, adapters, data=DATA):
    # 只让当前学生看原图做题，再把同一回答交给两种输入分支评分。
    set_adapter_mode(adapters, True)
    batch = []
    for sample in samples:
        name, = sample["images"]
        rgb = Image.open(data / name).convert("RGB")
        q = question(sample, "student")
        tq = question(sample, "teacher")
        if sample["label"] or not tq.startswith(q+"\n\nKinect") or "Kinect" in q:
            raise ValueError("Invalid student / teacher input")
        student = build_inputs(proc, model.device, rgb, q)
        teacher = build_inputs(proc, model.device, rgb, tq)
        response, eos = generate_response(model, student, 12)
        ids = response[0].tolist()
        record = dict(image=name, response_ids=ids, eos=eos,
                      text=proc.tokenizer.decode(ids, skip_special_tokens=True))
        batch.append((student, teacher, response, record))
    return batch


@torch.no_grad()
def checkpoint(path, model, adapters, params, anchor):
    teacher, response, reference = anchor
    frozen = teacher_score(model, adapters, teacher, response)
    diff = (frozen-reference).abs().max().item()
    if not diff <= 1e-6:
        raise RuntimeError("Frozen teacher drift")
    weights = {k:p.detach().cpu().contiguous() for k,p in params.items()}
    if not all(torch.isfinite(v).all() for v in weights.values()) or not any(
            v.count_nonzero() for k,v in weights.items() if k.endswith("lora_B")):
        raise RuntimeError("No finite adapter update")
    save_file(weights, path)
    for layer in adapters.values():
        layer.lora_B.zero_()
    reload_adapter(adapters, path)
    if any(not torch.equal(weights[k],p.cpu()) for k,p in params.items()):
        raise RuntimeError("Adapter reload mismatch")
    return diff


@torch.no_grad()
def fixed_replay(model, adapters, batch):
    total, count = 0., 0
    for student, teacher, response, _ in batch:
        t = teacher_score(model, adapters, teacher, response)
        s = token_log_distributions(model, student, response)
        total += reverse_kl(s,t).sum().item()
        count += response.numel()
    return total/count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--gate", choices=["uniform","depth","kl"], help="Phase 6.2 frozen first-token weighting")
    parser.add_argument("--out", type=Path, default=ROOT/"runs"/time.strftime("nyu-opsd-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    seed, lr, batch_size = 42, args.lr, 8
    if not math.isfinite(lr) or lr <= 0:
        parser.error("Expected a positive learning rate")
    torch.manual_seed(seed)
    data = args.data.resolve(strict=True)
    samples = read_split("train",data)
    if not samples or len(samples)%batch_size or len({s["images"][0] for s in samples}) != len(samples):
        raise ValueError("Expected distinct NYU training frames in full batches")
    random.Random(seed).shuffle(samples)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model, proc = load_base(args.model)
    adapters = attach_adapters(model, **LORA)
    params = adapter_parameters(adapters)
    if {id(p) for p in params.values()} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Unexpected trainable tensors")
    optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0)
    info = dict(model=str(args.model.resolve()), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                transformers=transformers.__version__, dtype="bfloat16", seed=seed, epochs=1,
                batch=batch_size, microbatch=1, optimizer="AdamW", lr=lr, weight_decay=0, clip=1,
                lora=LORA, projections=["q_proj","v_proj"], trainable=sum(p.numel() for p in params.values()),
                max_new_tokens=12, rollout="greedy, exclude EOS", objective="mean reverse KL over rollout tokens",
                data_relative=Path(os.path.relpath(data,out)).as_posix(),
                train_sha256=hashlib.sha256((data/"train.jsonl").read_bytes()).hexdigest())
    save_json(out/"config.json", info)
    weights = None
    if args.gate:
        from phase62_gate import select
        weights = select(samples,info["train_sha256"],args.model,args.gate)
        info.update(gate=args.gate, objective="weighted token reverse KL / sum of batch token weights",
                    initial_sha256=hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes()
                                                            for p in params.values())).hexdigest())
        save_json(out/"config.json",info)
        save_json(out/"weights.json",weights)
    records, steps = [], []
    start = time.perf_counter()
    for step, i in enumerate(range(0,len(samples),batch_size),1):
        batch = rollout_batch(samples[i:i+batch_size], model, proc, adapters, data)
        # 空方向词列表关闭旧合成任务的标注统计，损失仍为完整词表逐 token 反向 KL。
        first = [weights[Path(r["image"]).stem] for _,_,_,r in batch] if weights else None
        loss, grad, tokens, current = optimize_batch(batch, model, adapters, params, optimizer, (),first)
        stats = dict(step=step, loss=loss, grad_norm=grad, tokens=tokens)
        if step == 1:
            anchor = current
            stats["teacher_drift"] = checkpoint(out/"step1.safetensors",model,adapters,params,anchor)
            stats["replay_after"] = fixed_replay(model,adapters,batch)
        stats["peak_gib"] = torch.cuda.max_memory_allocated()/2**30
        steps.append(stats)
        records.extend(dict(step=step, **r) for _,_,_,r in batch)
        save_json(out/"steps.json", steps)
        save_json(out/"rollouts.json",records)
        print(stats,flush=True)
        del batch
    drift = checkpoint(out/"adapter.safetensors",model,adapters,params,anchor)
    summary = dict(steps=len(steps), images=len(records), tokens=sum(r["tokens"] for r in steps),
                   teacher_anchor_drift=drift, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, reload_checked=True,
                   seconds=time.perf_counter()-start)
    save_json(out/"summary.json",summary)
    print(summary, out)


if __name__ == "__main__":
    main()
