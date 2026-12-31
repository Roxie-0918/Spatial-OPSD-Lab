"""Matched paired PCGrad and ordinary full-token OPSD on the frozen Phase 6.7 gate."""
import argparse
import time
from pathlib import Path

import torch
import transformers
from phase65_train import (BATCH, DATA, LIMIT, LORA, LR, SEED, adapter_parameters,
                           attach_adapters, checkpoint, fingerprint, load_base,
                           read_split, rollout, save_json)
from phase67_gate import freeze, read, sha
from train_nyu_opsd import reverse_kl, teacher_score, token_log_distributions

PRIOR=DATA.parent/"phase67-01"
METHODS=("ordinary","pcgrad")


def project_pair(a,b):
    """Two-task PCGrad, using the original pair for both projections (Yu et al. 2020)."""
    dot=a.dot(b)
    if dot.item()>=0:
        return a,b
    return a-b*(dot/b.dot(b)), b-a*(dot/a.dot(a))


def cosine(a,b):
    denom=a.norm()*b.norm()
    return (a.dot(b)/denom).item() if denom.item()>0 else None


def flatten(xs):
    return torch.cat([x.detach().reshape(-1) for x in xs])


def update(batch,model,adapters,params,optimizer,method):
    tensors=list(params.values())
    n=sum(r.numel() for _,_,r,_ in batch)
    optimizer.zero_grad(set_to_none=True)
    vectors=[]
    value=0.
    for s,t,r,log in batch:
        target=teacher_score(model,adapters,t,r)
        if not vectors:
            anchor=(t,r,target)
        student=token_log_distributions(model,s,r)
        per=reverse_kl(student,target)
        loss=per.sum()/n
        if not torch.isfinite(loss) or loss.item() < -1e-5 or target.requires_grad:
            raise ValueError("Invalid KL")
        value+=loss.item()
        log.update(first_kl=per[0].item(),mean_token_kl=per.mean().item())
        # Release each forward graph before the next image. Only LoRA gradients are stored.
        vectors.append(flatten(torch.autograd.grad(loss,tensors)))
        del student,per,loss
    combined=torch.zeros_like(vectors[0])
    diagnostics=[]
    for j in range(0,len(vectors),2):
        r1,r2=batch[j][3],batch[j+1][3]
        if r1["id"]!=r2["id"] or (r1["order"],r2["order"])!=("orig","swap"):
            raise ValueError("Unexpected pair")
        a,b=[v.double() for v in vectors[j:j+2]]
        u,v=project_pair(a,b) if method=="pcgrad" else (a,b)
        combined.add_(u.float()).add_(v.float())
        diagnostics.append(dict(id=r1["id"],cos_before=cosine(a,b),cos_after=cosine(u,v),
                                norm_a=a.norm().item(),norm_b=b.norm().item(),
                                sum_before=(a+b).norm().item(),sum_after=(u+v).norm().item()))
    for p,g in zip(tensors,combined.split([p.numel() for p in tensors]),strict=True):
        p.grad=g.reshape_as(p).clone()
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise ValueError("Base parameter changed")
    norm=torch.nn.utils.clip_grad_norm_(tensors,1.,error_if_nonfinite=True).item()
    before=flatten(tensors)
    optimizer.step()
    # Positive alignment means a first-order decrease along the actual optimizer step.
    descent=(before-flatten(tensors)).double()
    for j,r in enumerate(diagnostics):
        a,b=[v.double() for v in vectors[2*j:2*j+2]]
        r.update(step_a=cosine(a,descent),step_b=cosine(b,descent))
    optimizer.zero_grad(set_to_none=True)
    return dict(loss=value,tokens=n,grad_norm=norm,update_norm=descent.norm().item()),diagnostics,anchor


def train(out):
    cfg=read(PRIOR/"gate/config.json")
    plan=read(PRIOR/"selection.json")
    if cfg["selection_sha256"]!=sha(PRIOR/"selection.json") or plan!=freeze():
        raise ValueError("Gate changed")
    for k,v in dict(lora=LORA,lr=LR,seed=SEED,scenes_per_step=BATCH,max_new_tokens=LIMIT,
                    torch=torch.__version__,transformers=transformers.__version__).items():
        if cfg[k]!=v:
            raise ValueError("Reference mismatch: "+k)
    samples=read_split("train",DATA)
    if len(samples)!=128 or any(r["label"] for r in samples):
        raise ValueError("Expected blank labels")
    index={Path(r["images"][0]).stem:r for r in samples}
    schedule=plan["schedule"]["gate"]
    if len(schedule)!=128 or len(set(schedule))!=24:
        raise ValueError("Schedule changed")
    ordered=[index[k] for k in schedule]
    torch.manual_seed(SEED)
    model,proc=load_base(Path(cfg["model"]))
    adapters=attach_adapters(model,**LORA)
    params=adapter_parameters(adapters)
    if {id(p) for p in params.values()}!={id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Unexpected trainable tensors")
    initial={k:p.detach().clone() for k,p in params.items()}
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"schedule.json",schedule)
    for method in METHODS:
        torch.manual_seed(SEED)
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(initial[k])
        if fingerprint(params)!=cfg["initial_sha256"]:
            raise ValueError("Different start")
        dest=out/method
        dest.mkdir()
        save_json(dest/"config.json",dict(cfg,method=method,script_sha256=sha(Path(__file__)),
                                          gpu=torch.cuda.get_device_name()))
        optimizer=torch.optim.AdamW(params.values(),lr=LR,weight_decay=0)
        start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        steps,answers,pairs=[],[],[]
        for step,i in enumerate(range(0,len(ordered),BATCH),1):
            batch=rollout(ordered[i:i+BATCH],"letter",model,proc,adapters)
            stats,records,current=update(batch,model,adapters,params,optimizer,method)
            if step==1:
                anchor=current
            steps.append(dict(step=step,**stats))
            answers.extend(dict(step=step,**r) for _,_,_,r in batch)
            pairs.extend(dict(step=step,**r) for r in records)
            if step==1 or step%4==0:
                for name,items in (("steps",steps),("rollouts",answers),("pairs",pairs)):
                    save_json(dest/(name+".json"),items)
                print(method,step,round(stats["loss"],6),round(time.perf_counter()-start,1),flush=True)
            del batch
        drift=checkpoint(dest/"adapter.safetensors",model,adapters,params,anchor)
        summary=dict(final_sha256=fingerprint(params),steps=len(steps),rollouts=len(answers),
                     tokens=sum(r["tokens"] for r in steps),teacher_anchor_drift=drift,reload_checked=True,
                     peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.perf_counter()-start)
        save_json(dest/"summary.json",summary)
        print(method,summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    train(parser.parse_args().out.resolve())
