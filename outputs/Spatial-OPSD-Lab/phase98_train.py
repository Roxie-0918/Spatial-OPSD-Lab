"""Matched four-arm LoRA experiment. Single-token horizon, current student, no answer labels."""
import random
import time
import tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file
from phase96_eval import (ROOT as P96,setup,prior,PLAN,adapter_parameters,require,sha,LAB,read,
                          fingerprint,lock,reload_adapter,save_json)
from phase97_probe import ROOT as P97,signals
from phase98_design import ROOT,SPEC,weights,ARMS,SEEDS
from phase98_cache import cache,data,fetch,tail,verify_live
from phase9_report import TRAIN
from train_opsd_smoke import reverse_kl


def flat(values):
    return torch.cat([v.detach().flatten() for v in values])


def cosine(x,y):
    return torch.nn.functional.cosine_similarity(x,y,dim=0).clamp(-1,1).item()


def step(m,params,opt,batch,cache_item,arm,inspect):
    normal,probes,t=cache_item
    params=list(params.values())
    opt.zero_grad(set_to_none=True)
    # Re-evaluate the changing last 8 layers on all six views at every update.
    with torch.no_grad():
        probe=tail(m,probes).reshape(4,5,-1)
    student=tail(m,normal)
    with torch.no_grad():
        scores=signals(torch.cat((student.detach()[:,None],probe),1))
        w=weights([0.]*4 if arm=="uniform" else scores[arm].tolist())
        ids=student.argmax(-1).tolist()
    kl=reverse_kl(student,t)
    loss=(kl*kl.new_tensor(w)).mean()
    require(torch.isfinite(kl).all() and min(kl.tolist())>=-1e-5 and not t.requires_grad,"KL")
    if inspect:
        ref=flat(torch.autograd.grad(kl.mean(),params,retain_graph=True))
    loss.backward()
    if inspect:
        before=cosine(ref,flat([x.grad for x in params]))
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
    require(norm>0 and all(x.grad is not None for x in params),"Gradient")
    diag=dict(pre=before,post=cosine(ref,flat([x.grad for x in params]))) if inspect else None
    opt.step()
    rows=[dict(id=r["id"],token=ids[k],weight=w[k],kl=kl[k].item(),
               **{name:v[k].item() for name,v in scores.items()}) for k,(r,_,_) in enumerate(batch)]
    return dict(loss=loss.item(),norm=norm,direction=diag,rows=rows)


def fit(m,p,a,params,initial,batches,tmp,seed,arm):
    key=arm+"-"+seed
    out=ROOT/key
    if (out/"train.json").exists():
        meta=read(out/"train.json")
        require(meta["protocol"]==sha(ROOT/"protocol.json") and meta["steps"]==sha(out/"steps.json"),key)
        reload_adapter(a,out/"adapter.safetensors")
        require(fingerprint(params)==meta["weights"],key)
        return
    out.mkdir(exist_ok=True)
    with torch.no_grad():
        for name,v in params.items():
            v.copy_(initial[name])
    start=fingerprint(params)
    require(start==read(prior(seed)/"plan.json")["initial"],"LoRA init")
    order=list(range(len(batches)))
    random.Random(int(seed)).shuffle(order)
    opt=torch.optim.AdamW(params.values(),lr=PLAN["lr"],weight_decay=0.)
    torch.cuda.reset_peak_memory_stats()
    log=[]
    t=time.monotonic()
    for k,j in enumerate(order,1):
        stats=step(m,params,opt,batches[j],fetch(tmp,j,m.device),arm,k==1 or k%10==0)
        log.append(dict(step=k,batch=j,**stats))
        if k==1 or k%20==0:
            print(key,k,round(stats["loss"],5),round(time.monotonic()-t,1),flush=True)
            save_json(out/"steps.json",log)
    require({int(x["step"].item()) for x in opt.state.values()}=={SPEC["steps"]},"AdamW")
    require(all(x.grad is None for x in m.parameters() if not x.requires_grad),"Frozen base")
    drift=verify_live(m,p,a,batches[0],tmp)
    cpu={n:v.detach().contiguous().cpu() for n,v in params.items()}
    require(all(torch.isfinite(x).all() for x in cpu.values()) and fingerprint(params)!=start,"Invalid LoRA")
    file=out/"adapter.safetensors"
    if not file.exists():
        save_file(cpu,file)
    with torch.no_grad():
        for x in params.values():
            x.zero_()
    reload_adapter(a,file)
    require(all(torch.equal(cpu[n],x.cpu()) for n,x in params.items()),"Reload mismatch")
    save_json(out/"train.json",dict(key=key,protocol=sha(ROOT/"protocol.json"),initial=start,
         weights=fingerprint(params),steps=sha(out/"steps.json"),drift=drift,adapter=sha(file),
         seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()/2**30))


def run():
    ROOT.mkdir(exist_ok=True)
    batches=data()
    lock(ROOT/"protocol.json",dict(spec=SPEC,train=sha(TRAIN/"split.json"),panels=sha(P96/"protocol.json"),
          dev=sha(P97/"summary.json"),lora=PLAN["lora"],lr=PLAN["lr"],clip=1,weight_decay=0,
          scripts={f:sha(LAB/f) for f in ("phase98_cache.py","phase98_train.py","phase98_design.py",
                    "phase97_probe.py","phase98_eval.py","train_opsd_smoke.py","phase9_data.py")}))
    m,p,a=setup()
    params=adapter_parameters(a)
    for x in params.values():
        x.requires_grad_(True)
    require({id(v) for v in params.values()}=={id(v) for v in m.parameters() if v.requires_grad},"Only LoRA")
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="frozen-") as temp:
        tmp=Path(temp)
        cache(m,p,a,batches,tmp)
        for seed in SEEDS:
            torch.manual_seed(int(seed))
            with torch.no_grad():
                for layer in a.values():
                    torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
                    layer.lora_B.zero_()
            initial={n:x.detach().clone() for n,x in params.items()}
            for arm in ARMS:
                fit(m,p,a,params,initial,batches,tmp,seed,arm)
    print("All adapters saved and verified.",flush=True)


if __name__=="__main__":
    run()
