"""Teacher-aware reweighting. No digit targets in the training loop."""
import random
import tempfile
import time
from pathlib import Path
import torch
from safetensors.torch import save_file
from phase99_design import ROOT,NEW,SEEDS,SPEC,assign,reliable
from phase99_eval import panel
from phase96_eval import (setup,prior,PLAN,adapter_parameters,require,sha,read,fingerprint,
                          lock,reload_adapter,save_json,set_adapter_mode)
from phase97_probe import lp,occlude,signals
from phase98_cache import cache,data,fetch,tail,verify_live
from phase98_train import cosine,flat,reverse_kl


@torch.no_grad()
def teacher(m,p,a,batches,tmp):
    # Same frozen base, derived row and column. Blank probes require no digit identity.
    set_adapter_mode(a,False)
    rows=[]
    start=time.monotonic()
    for j,batch in enumerate(batches):
        t=fetch(tmp,j,m.device)[2]
        masked=lp(m,p,[(occlude(im,k),r["locate"]) for r,im,places in batch for k in places])
        tv=(masked.exp().view(4,4,-1)-t.exp()[:,None]).abs().sum(-1)/2
        for n,(r,_,_) in enumerate(batch):
            row=dict(id=r["id"],confidence=t[n].max().exp().item(),token=t[n].argmax().item(),
                     **dict(zip(("tv_target","tv_row","tv_column","tv_opposite"),tv[n].tolist(),strict=True)))
            rows.append(dict(**row,trust=reliable(row)))
        if (j+1)%20==0:
            print("Teacher probe",j+1,round(time.monotonic()-start,1),flush=True)
    set_adapter_mode(a,True)
    lock(ROOT/"teacher.json",rows)
    return rows


def update(m,params,opt,batch,cache_item,arm,inspect,teachers):
    normal,probes,t=cache_item
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        probe=tail(m,probes).reshape(4,5,-1)
    student=tail(m,normal)
    with torch.no_grad():
        scores=signals(torch.cat((student.detach()[:,None],probe),1))
        ids=student.argmax(-1).tolist()
        require([r["id"] for r,_,_ in batch]==[r["id"] for r in teachers],"Misaligned teacher")
        w=assign(arm,scores["spatial"].tolist(),[r["trust"] for r in teachers])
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


def fit(m,p,a,initial,batches,tmp,seed,arm,trust):
    key=arm+"-"+seed
    out=ROOT/key
    params=adapter_parameters(a)
    if (out/"train.json").exists():
        meta=read(out/"train.json")
        require(meta["protocol"]==sha(ROOT/"protocol.json") and meta["steps"]==sha(out/"steps.json")
                and meta["teacher"]==sha(ROOT/"teacher.json"),key)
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
        stats=update(m,list(params.values()),opt,batches[j],fetch(tmp,j,m.device),arm,
                     k==1 or k%10==0,trust[4*j:4*j+4])
        log.append(dict(step=k,batch=j,**stats))
        if k==1 or k%20==0:
            print(key,k,round(stats["loss"],5),round(time.monotonic()-t,1),flush=True)
            save_json(out/"steps.json",log)
    require({int(x["step"].item()) for x in opt.state.values()}=={60},"AdamW")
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
    save_json(out/"train.json",dict(key=key,protocol=sha(ROOT/"protocol.json"),initial=start,teacher=sha(ROOT/"teacher.json"),
         weights=fingerprint(params),steps=sha(out/"steps.json"),drift=drift,adapter=sha(file),
         seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()/2**30))


def run():
    ROOT.mkdir(exist_ok=True)
    panel(False)
    batches=data()
    m,p,a=setup()
    params=adapter_parameters(a)
    for x in params.values():
        x.requires_grad_(True)
    require({id(v) for v in params.values()}=={id(v) for v in m.parameters() if v.requires_grad},"Only LoRA")
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="frozen-") as temp:
        tmp=Path(temp)
        cache(m,p,a,batches,tmp)
        trust=teacher(m,p,a,batches,tmp)
        for seed in SEEDS:
            torch.manual_seed(int(seed))
            with torch.no_grad():
                for layer in a.values():
                    torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
                    layer.lora_B.zero_()
            initial={n:x.detach().clone() for n,x in params.items()}
            for arm in NEW:
                fit(m,p,a,initial,batches,tmp,seed,arm,trust)
    print("All new adapters saved and verified.",flush=True)


if __name__=="__main__":
    run()
