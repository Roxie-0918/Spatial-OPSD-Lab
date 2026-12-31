"""Phase 6.5: paired-order on-policy distillation, two matched LoRA runs."""
import argparse
import hashlib
import random
import time
from pathlib import Path

import torch
import transformers
from PIL import Image

from phase64_probe import DATA, ORDERS, questions
from train_nyu_opsd import (LORA, adapter_parameters, attach_adapters, build_inputs, checkpoint,
                            generate_response, load_base, optimize_batch, read_split,
                            save_json, set_adapter_mode)

MODES = ("letter", "plain")
SEED = 42
BATCH = 4
LR = 3e-5
LIMIT = 12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(params):
    return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in params.values())).hexdigest()


@torch.no_grad()
def rollout(samples, mode, model, proc, adapters):
    set_adapter_mode(adapters, True)
    batch = []
    for sample in samples:
        image, = sample["images"]
        rgb = Image.open(DATA/image).convert("RGB")
        texts = questions(sample, mode)
        for order,(s,t) in zip(("orig","swap"), ORDERS, strict=True):
            if "Kinect" in texts[s] or not texts[t].startswith(texts[s]+"\n\nKinect"):
                raise ValueError("Unexpected privileged input")
            student = build_inputs(proc, model.device, rgb, texts[s])
            teacher = build_inputs(proc, model.device, rgb, texts[t])
            response, eos = generate_response(model, dict(student), LIMIT)
            ids = response[0].tolist()
            record = dict(id=Path(image).stem, order=order, response_ids=ids, eos=eos,
                          text=proc.tokenizer.decode(ids, skip_special_tokens=True))
            batch.append((student, teacher, response, record))
    return batch


def train(out, mode, model, proc, adapters, params, samples, config):
    out.mkdir()
    if fingerprint(params) != config["initial_sha256"]:
        raise RuntimeError("Mismatched initialization")
    save_json(out/"config.json", dict(config, mode=mode))
    optimizer = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    records, steps = [], []
    for step, i in enumerate(range(0,len(samples),BATCH), 1):
        batch = rollout(samples[i:i+BATCH], mode, model, proc, adapters)
        # Weight 1 preserves ordinary token averaging and logs the first-position KL.
        loss, grad, count, current = optimize_batch(batch,model,adapters,params,optimizer,(),[1.]*len(batch))
        if step == 1:
            anchor = current
        records.extend(dict(step=step, **r) for _,_,_,r in batch)
        steps.append(dict(step=step, loss=loss, grad_norm=grad, tokens=count))
        save_json(out/"steps.json", steps)
        save_json(out/"rollouts.json",records)
        if step == 1 or step % 4 == 0:
            print(mode,step,round(loss,6),count,round(time.perf_counter()-start,1),flush=True)
        del batch
    drift = checkpoint(out/"adapter.safetensors",model,adapters,params,anchor)
    if fingerprint(params) == config["initial_sha256"]:
        raise RuntimeError("Adapter did not change")
    summary = dict(steps=len(steps), rollouts=len(records), tokens=sum(r["tokens"] for r in steps),
                   teacher_anchor_drift=drift, reload_checked=True, final_sha256=fingerprint(params),
                   peak_gib=torch.cuda.max_memory_allocated()/2**30, seconds=time.perf_counter()-start)
    save_json(out/"summary.json",summary)
    print(mode,summary,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    samples = read_split("train", DATA)
    if len(samples)!=128 or len({s["images"][0] for s in samples})!=128 or any(s["label"] for s in samples):
        raise ValueError("Expected 128 unique training frames with blank labels")
    random.Random(SEED).shuffle(samples)
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(SEED)
    model, proc = load_base(args.model)
    adapters = attach_adapters(model, **LORA)
    params = adapter_parameters(adapters)
    if {id(p) for p in params.values()} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Unexpected trainable tensors")
    initial = {k:p.detach().clone() for k,p in params.items()}
    cfg = dict(model=str(args.model.resolve()), seed=SEED, initial_sha256=fingerprint(params),
               train_sha256=digest(DATA/"train.jsonl"), script_sha256=digest(Path(__file__)),
               gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
               lora=LORA, lr=LR, epochs=1, optimizer="AdamW", weight_decay=0, clip=1, max_new_tokens=LIMIT,
               scenes_per_step=BATCH, orders=["orig","swap"], rollout="greedy, EOS excluded",
               objective="mean full-vocabulary reverse KL over generated tokens in the batch")
    for mode in MODES:
        torch.manual_seed(SEED)
        with torch.no_grad():
            for key,p in params.items():
                p.copy_(initial[key])
        train(out/mode, mode, model, proc, adapters, params, samples, cfg)


if __name__ == "__main__":
    main()
