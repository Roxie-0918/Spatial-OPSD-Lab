"""Matched forward and half-half KL arms. Reference = Phase 6.8 ordinary, without PCGrad."""
import argparse
import time
from pathlib import Path

import torch
import transformers

from phase65_train import (BATCH, DATA, LIMIT, LORA, LR, SEED, adapter_parameters,
                           attach_adapters, checkpoint, fingerprint, load_base,
                           read_split, rollout, save_json)
from phase67_gate import freeze, read, sha
from phase68_train import flatten
from train_nyu_opsd import reverse_kl, teacher_score, token_log_distributions

REF = DATA.parent/"phase68-01"
ARMS = ("forward", "mixed")


def objective(student, teacher, arm):
    if teacher.requires_grad or student.shape != teacher.shape:
        raise ValueError("Expected fixed teacher on the student trajectory")
    rev = reverse_kl(student, teacher)
    fwd = reverse_kl(teacher, student)
    return {"forward":fwd, "mixed":(rev+fwd)*.5, "ordinary":rev}[arm], rev, fwd


def update(batch, model, adapters, params, optimizer, arm):
    # Same pair sums, loss denominator and precision as the Phase 6.8 ordinary arm.
    tensors = list(params.values())
    count = sum(r.numel() for _,_,r,_ in batch)
    optimizer.zero_grad(set_to_none=True)
    vectors = []
    total = 0.
    for s,t,r,log in batch:
        teacher = teacher_score(model,adapters,t,r)
        if not vectors:
            anchor = (t,r,teacher)
        student = token_log_distributions(model,s,r)
        per, rev, fwd = objective(student,teacher,arm)
        loss = per.sum()/count
        if not torch.isfinite(loss) or loss.item() < -1e-5:
            raise ValueError("Invalid KL")
        total += loss.item()
        log.update(first_kl=per[0].item(), mean_token_kl=per.mean().item(),
                   mean_reverse=rev.mean().item(), mean_forward=fwd.mean().item())
        vectors.append(flatten(torch.autograd.grad(loss,tensors)))
        del student, teacher, loss, per, rev, fwd
    combined = torch.zeros_like(vectors[0])
    for i in range(0,len(vectors),2):
        combined.add_(vectors[i]).add_(vectors[i+1])
    for p,g in zip(tensors,combined.split([p.numel() for p in tensors]),strict=True):
        p.grad = g.reshape_as(p).clone()
    norm = torch.nn.utils.clip_grad_norm_(tensors,1.,error_if_nonfinite=True).item()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return dict(loss=total, tokens=count, grad_norm=norm),anchor


def train(out):
    cfg = read(REF/"ordinary/config.json")
    plan = freeze()
    schedule = read(REF/"schedule.json")
    if (plan != read(DATA.parent/"phase67-01/selection.json") or plan["schedule"]["gate"] != schedule or
        cfg["script_sha256"] != sha(Path(__file__).with_name("phase68_train.py")) or
        cfg["train_sha256"] != sha(DATA/"train.jsonl")):
        raise ValueError("Reference changed")
    for k,v in dict(lora=LORA,lr=LR,seed=SEED,scenes_per_step=BATCH,max_new_tokens=LIMIT,
                    torch=torch.__version__,transformers=transformers.__version__,method="ordinary").items():
        if cfg[k] != v:
            raise ValueError(k)
    samples = read_split("train",DATA)
    index = {Path(r["images"][0]).stem:r for r in samples}
    if len(index)!=128 or any(r["label"] for r in samples) or len(schedule)!=128 or len(set(schedule))!=24:
        raise ValueError("Training input check failed")
    ordered = [index[k] for k in schedule]
    torch.manual_seed(SEED)
    model,proc = load_base(Path(cfg["model"]))
    adapters = attach_adapters(model,**LORA)
    params = adapter_parameters(adapters)
    if {id(p) for p in params.values()} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Unexpected trainable parameters")
    initial = {k:p.detach().clone() for k,p in params.items()}
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"schedule.json",schedule)
    for arm in ARMS:
        torch.manual_seed(SEED)
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(initial[k])
        if fingerprint(params)!=cfg["initial_sha256"]:
            raise ValueError("Different initialization")
        dest = out/arm
        dest.mkdir()
        save_json(dest/"config.json",dict(cfg,method=arm,reverse_fraction=0 if arm=="forward" else .5,
            objective="mean "+arm+" KL per non-EOS answer token",script_sha256=sha(Path(__file__)),
            trainer_sha256=sha(Path(__file__)), gpu=torch.cuda.get_device_name()))
        optimizer = torch.optim.AdamW(params.values(),lr=LR,weight_decay=0)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        logs, steps = [], []
        for step, i in enumerate(range(0,len(ordered),BATCH),1):
            batch = rollout(ordered[i:i+BATCH],"letter",model,proc,adapters)
            stats, current = update(batch,model,adapters,params,optimizer,arm)
            if step == 1:
                anchor = current
            steps.append(dict(step=step,**stats))
            logs.extend(dict(step=step,**r) for _,_,_,r in batch)
            if step == 1 or step%4 == 0:
                save_json(dest/"steps.json",steps)
                save_json(dest/"rollouts.json",logs)
                print(arm,step,round(stats["loss"],6),round(time.perf_counter()-start,1),flush=True)
            del batch
        drift = checkpoint(dest/"adapter.safetensors",model,adapters,params,anchor)
        info = dict(final_sha256=fingerprint(params),steps=len(steps),rollouts=len(logs),
                    tokens=sum(x["tokens"] for x in steps),teacher_anchor_drift=drift,reload_checked=True,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.perf_counter()-start)
        if info["final_sha256"]==cfg["initial_sha256"] or drift>1e-6:
            raise ValueError("Checkpoint verification failed")
        save_json(dest/"summary.json",info)
        print(arm, info,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train","eval"))
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    if args.stage == "train":
        train(args.out.resolve())
    else:
        from phase67_eval import evaluate
        evaluate(args.out.resolve(),ARMS)
