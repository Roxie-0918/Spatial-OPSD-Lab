"""Development-only capacity and teacher reliability probes, no answer labels."""
import random
import tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file
from phase916_run import (setup,prepare,prefix,tail,items,lp,select,adapter_parameters,set_adapter_mode,
    fingerprint,reload_adapter,lock,reverse_kl,init_dir,crop,OCR)
from phase916_design import ROOT as OLD, SEEDS, read, sha, require, locate, positions, verified, endpoint
from phase915_run import prepare as dev_panel, DEV
from phase917_probe import cached
ROOT=OLD.parent/"phase918-dev02"


@torch.no_grad()
def build(m,p,a,g,images,dev,views,tmp,idx,pos):
    set_adapter_mode(a,False)
    logs=[]
    for j in range(60):
        batch=idx[2*j:2*j+2]
        b=items(g,images,batch,pos)
        natural=lp(m,p,b["T2"])
        stress=list(b["T2"])
        for n,i in enumerate(batch):
            if (j*2+n)%4==0:
                z=(pos[i]+1)%25
                for v in range(2):
                    stress[2*n+v]=(crop(images[i,v],z),OCR)
        bad=lp(m,p,stress)
        t=lp(m,p,b["T3"]) if j<8 else None
        if j<8:
            torch.save((prefix(m,p,b["student"]),prefix(m,p,b["T0"]),t),tmp/f"tiny{j}.pt")
        torch.save((prefix(m,p,b["T1"]),natural,bad),tmp/f"all{j}.pt")
        record=dict(ids=batch)
        for name,target in [("natural",natural),("stress",bad)]:
            probs=target.exp().view(2,2,-1)
            record[name]=dict(tv=((probs[:,0]-probs[:,1]).abs().sum(-1)/2).tolist(),
                              confidence=probs.amax(-1).amin(1).tolist(),tokens=target.argmax(-1).tolist())
        logs.append(record)
        if j%15==0:
            print("cache",j,flush=True)
    plans=positions(verified(DEV,"base","base"),48)
    jobs=[(views[i,v],locate(z)) for i,z in enumerate(plans) if z is not None for v in range(3)]
    for j in range(0,len(jobs),4):
        torch.save(prefix(m,p,jobs[j:j+4]),tmp/f"dev{j}.pt")
    lock(ROOT/"signals.json",logs)
    set_adapter_mode(a,True)
    return logs,len(jobs)


def weights(logs,mode,arm):
    if arm=="repeat":
        return [1.]*120
    # Keep both examples of each pair together. Normalize over all pairs, not individual batches.
    tv=[v for r in logs for v in r[mode]["tv"]]
    conf=[v for r in logs for v in r[mode]["confidence"]]
    if arm=="random":
        random.Random(91801).shuffle(tv)
    raw={"repeat":[1.]*120,"uniform":[1.]*120,"confidence":conf,"tv":tv,"random":tv,
         "joint":[v*c for v,c in zip(tv,conf)]}[arm]
    z=[0.05+v for v in raw]
    return [v*len(z)/sum(z) for v in z]


def fit(m,p,a,tmp,logs,n,mode,arm,seed):
    key=f"{mode}-{arm}-{seed}"
    dest=ROOT/key
    dest.mkdir(exist_ok=True)
    if (dest/"result.json").exists():
        return
    tiny=arm=="repeat"
    params=adapter_parameters(a)
    torch.manual_seed(int(seed))
    with torch.no_grad():
        for layer in a.values():
            torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
            layer.lora_B.zero_()
    start=fingerprint(params)
    require(start==read(init_dir(seed)/"plan.json")["initial"],key)
    opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.)
    ws=weights(logs,mode,arm)
    def get(j):
        if tiny:
            x,y,t=cached(tmp/f"tiny{j}.pt",m.device)
            return (x if mode=="route" else y),t
        x,u,v=cached(tmp/f"all{j}.pt",m.device)
        return x,(u if mode=="natural" else v)
    @torch.no_grad()
    def measurements():
        out=[]
        for j in range(8):
            x,t=get(j)
            s=tail(m,x)
            out.extend(zip(s.argmax(-1).tolist(),t.argmax(-1).tolist(),reverse_kl(s,t).tolist()))
        return [list(v) for v in out]
    checks={}
    if tiny:
        checks["0"]=measurements()
    steps=[]
    rng=random.Random(int(seed))
    for epoch in range(15 if tiny else 1):
        order=list(range(8 if tiny else 60))
        rng.shuffle(order)
        for j in order:
            x,t=get(j)
            opt.zero_grad(set_to_none=True)
            kl=reverse_kl(tail(m,x),t)
            require(not t.requires_grad and torch.isfinite(kl).all() and kl.min()>=-1e-5,"KL")
            w=kl.new_tensor(ws[2*j:2*j+2]).repeat_interleave(2)
            loss=(kl*w).mean()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True).item()
            require(norm>0 and all(v.grad is not None for v in params.values()),key)
            opt.step()
            steps.append(dict(batch=j,kl=kl.tolist(),loss=loss.item(),norm=norm))
            if tiny and len(steps) in (8,40,80,120):
                checks[str(len(steps))]=measurements()
    require(all(t.grad is None for t in m.parameters() if not t.requires_grad),"Base grads")
    file=dest/"adapter.safetensors"
    with torch.no_grad():
        state={k:v.detach().contiguous().cpu() for k,v in params.items()}
        require(start!=fingerprint(params) and all(torch.isfinite(t).all() for t in state.values()),key)
        if not file.exists():
            save_file(state,file)
        for v in params.values():
            v.zero_()
        reload_adapter(a,file)
        require(all(torch.equal(state[k],v.cpu()) for k,v in params.items()),key)
        preds=[] if tiny else [tok for j in range(0,n,4)
              for tok in tail(m,cached(tmp/f"dev{j}.pt",m.device)).argmax(-1).tolist()]
    lock(dest/"steps.json",steps)
    lock(dest/"result.json",dict(protocol=sha(ROOT/"protocol.json"),signals=sha(ROOT/"signals.json"),
          initial=start,weights=fingerprint(params),adapter=sha(file),steps=sha(dest/"steps.json"),
          gates=ws,probe=checks,dev=preds))
    print(key,len(steps),flush=True)


def run():
    ROOT.mkdir(exist_ok=True)
    groups,images=prepare()
    dev,views=dev_panel(DEV)
    sel=read(OLD/"selection.json")
    idx,pos=sel["selected"],sel["positions"]
    require(len(idx)==120,"Size")
    jobs=[(k,"repeat","913") for k in ("route","reader")]+[(k,arm,s) for s in SEEDS for k in
          ("natural","stress") for arm in ("uniform","confidence","tv","joint","random")]
    lock(ROOT/"protocol.json",dict(code=sha(Path(__file__)),parent=sha(OLD/"protocol.json"),jobs=list(map(list,jobs)),
         selected=sha(OLD/"selection.json"),dev=sha(DEV/"base.csv"),purpose="exploratory only, repeated development",
         stress="offset predicted teacher cell by one modulo 25 for every fourth pair, unchanged student coordinate",
         metric="first token original + target; original + target + opposite; all 48; fixed base plans",
         capacity="first 16 training pairs, teacher correct crop, single seed 15 epochs, no test claim"))
    m,p,a=setup()
    params=adapter_parameters(a)
    for v in params.values():
        v.requires_grad_(True)
    require({id(v) for v in params.values()}=={id(t) for t in m.parameters() if t.requires_grad},"LoRA")
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="cache-") as d:
        tmp=Path(d)
        logs,n=build(m,p,a,groups["train"],images["train"],dev,views,tmp,idx,pos)
        for job in jobs:
            fit(m,p,a,tmp,logs,n,*job)
        set_adapter_mode(a,False)
        with torch.no_grad():
            items0=items(groups["train"],images["train"],idx[:2],pos)
            t=cached(tmp/"all0.pt",m.device)[1]
            drift=(lp(m,p,items0["T2"])-t).abs().max().item()
            require(drift<=1e-6,"Teacher drift")
        lock(ROOT/"audit.json",dict(drift=drift,results={f.name:sha(f/"result.json") for f in ROOT.iterdir()
             if (f/"result.json").exists()}))


if __name__=="__main__":
    run()
