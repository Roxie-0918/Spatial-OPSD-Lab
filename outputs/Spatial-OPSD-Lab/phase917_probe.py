"""Development diagnostic. Does the same crop target transfer to coordinate queries?"""
from pathlib import Path
import random
import tempfile
import time
import torch
from safetensors.torch import save_file
from phase916_run import (setup, prepare, prefix, tail, items, lp, select, adapter_parameters, set_adapter_mode,
                          fingerprint, reload_adapter, lock, reverse_kl, init_dir)
from phase916_design import ROOT as PREV, SEEDS, read, sha, require, locate, direct, endpoint, positions, verified
from phase915_run import prepare as dev_panel, DEV

ROOT=PREV.parent/"phase917-dev"


def protocol():
    return dict(purpose="development: compare first-token training fit and whole-image reading",
                train="9.16 T3 teacher, identical train batches and seed order, replace route by true coordinate",
                test="9.15 dev only; route, supplied true location and frozen base predicted location; no crop at test",
                invalid="no fallback, missing predicted location counts wrong",
                scoring="unrestricted greedy first answer token only; no EOS requirement",
                seeds=list(SEEDS),epochs=1,batch=4,lr=1e-4,clip=1,decay=0,
                code=sha(Path(__file__)),previous=sha(PREV/"protocol.json"),dev=sha(DEV/"protocol.json"),
                source=sha(DEV/"base.csv"),teacher=sha(PREV/"teacher.json"),selection=sha(PREV/"selection.json"),
                weights={k:sha(PREV/k/"train.json") for k in ["T3-"+s for s in SEEDS]})


def cached(path,device):
    return torch.load(path,map_location=device,weights_only=True)


@torch.no_grad()
def store(m,p,a,group,images,tmp,indices,pos):
    set_adapter_mode(a,False)
    prior=read(PREV/"teacher.json")
    for step in range(len(indices)//2):
        batch=items(group,images,indices[2*step:2*step+2],pos)
        t=lp(m,p,batch["T3"])
        require(t.argmax(-1).tolist()==[r["teachers"]["T3"]["token"] for r in prior[4*step:4*step+4]],"Teacher")
        # T0 inputs are full images with an explicit coordinate. T3 reads the target crop.
        torch.save((prefix(m,p,batch["T0"]),t),tmp/f"{step}.pt")
        if step%15==0:
            print("cached",step,flush=True)
    set_adapter_mode(a,True)


def fit(m,p,a,tmp,n,seed,first):
    dest=ROOT/("reader-"+seed)
    dest.mkdir(exist_ok=True)
    if (dest/"train.json").exists():
        meta=read(dest/"train.json")
        require(sha(dest/"adapter.safetensors")==meta["adapter"] and sha(dest/"steps.json")==meta["steps"]
                and sha(ROOT/"protocol.json")==meta["protocol"],seed)
        return
    params=adapter_parameters(a)
    torch.manual_seed(int(seed))
    with torch.no_grad():
        for layer in a.values():
            torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
            layer.lora_B.zero_()
    start=fingerprint(params)
    require(start==read(init_dir(seed)/"plan.json")["initial"],seed)
    order=list(range(n))
    random.Random(int(seed)).shuffle(order)
    require(order==[r["batch"] for r in read(PREV/("T3-"+seed)/"steps.json")],"Matched order")
    opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.)
    torch.cuda.reset_peak_memory_stats()
    rows=[]
    tic=time.monotonic()
    for j in order:
        x,t=cached(tmp/f"{j}.pt",m.device)
        opt.zero_grad(set_to_none=True)
        kl=reverse_kl(tail(m,x),t)
        require(not t.requires_grad and kl.shape==(4,) and torch.isfinite(kl).all() and kl.min()>=-1e-5,"KL")
        kl.mean().backward()
        norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True).item()
        require(norm>0 and all(v.grad is not None for v in params.values()),"Gradients")
        opt.step()
        rows.append(dict(batch=j,kl=kl.tolist(),norm=norm))
    require({int(d["step"].item()) for d in opt.state.values()}=={n},"Optimizer")
    require(all(t.grad is None for t in m.parameters() if not t.requires_grad),"Base gradients")
    with torch.no_grad():
        x,t=cached(tmp/"0.pt",m.device)
        require(torch.equal(tail(m,x),lp(m,p,first["T0"])),"Updated replay")
        set_adapter_mode(a,False)
        drift=(lp(m,p,first["T3"])-t).abs().max().item()
        set_adapter_mode(a,True)
        require(drift<=1e-6,"Teacher drift")
        state={k:v.detach().contiguous().cpu() for k,v in params.items()}
        require(start!=fingerprint(params) and all(torch.isfinite(t).all() for t in state.values()),"Weights")
        file=dest/"adapter.safetensors"
        if not file.exists():
            save_file(state,file)
        for v in params.values():
            v.zero_()
        reload_adapter(a,file)
        require(all(torch.equal(state[k],v.cpu()) for k,v in params.items()),"Reload")
    lock(dest/"steps.json",rows)
    lock(dest/"train.json",dict(weights=fingerprint(params),adapter=sha(file),steps=sha(dest/"steps.json"),initial=start,
         protocol=sha(ROOT/"protocol.json"),peak=torch.cuda.max_memory_allocated()/2**30,
         drift=drift,seconds=time.monotonic()-tic))
    print("fit",seed,flush=True)


@torch.no_grad()
def probe(m,p,a,group,images,tmp,indices,pos,dev,views):
    # Compute each prefix once. Only the LoRA tail varies between models.
    plans=positions(verified(DEV,"base","base"),len(dev))
    modes=["route","reader"]
    models=["base"]+[arm+"-"+s for arm in ("T3","reader") for s in SEEDS]
    outputs={k:{} for k in models}
    for split in ("train","dev"):
        for mode in modes+([] if split=="train" else ["predicted"]):
            name=split+"-"+mode
            jobs=[]
            if split=="train":
                for i in indices:
                    q=direct(group[i]) if mode=="route" else locate(endpoint(5,group[i]))
                    jobs.extend((i,v,images[i,v],q) for v in range(2))
            else:
                for i,b in enumerate(dev):
                    if mode=="predicted" and plans[i] is None:
                        continue
                    q=direct(b["moves"]) if mode=="route" else locate(plans[i] if mode=="predicted" else b["target"])
                    jobs.extend((i,v,views[i,v],q) for v in range(3))
            todo=[k for k in models if k=="base" or (k.startswith("T3")== (mode=="route"))]
            for k in todo:
                outputs[k][name]=[]
            set_adapter_mode(a,False)
            for start in range(0,len(jobs),4):
                chunk=jobs[start:start+4]
                if split=="train":
                    x,t=cached(tmp/f"{start//4}.pt",m.device)
                else:
                    t=None
                if name!="train-reader":
                    x=prefix(m,p,[(im,q) for _,_,im,q in chunk])
                # Adapter switching after prefix capture leaves the frozen layers unchanged.
                for k in todo:
                    select(a,k,(PREV if k.startswith("T3") else ROOT)/k)
                    logits=tail(m,x)
                    kl=reverse_kl(logits,t).tolist() if t is not None else [None]*len(chunk)
                    for job,token,loss in zip(chunk,logits.argmax(-1).tolist(),kl,strict=True):
                        outputs[k][name].append(dict(id=job[0],v=job[1],token=token,kl=loss))
                set_adapter_mode(a,False)
            print(name,len(jobs),flush=True)
    lock(ROOT/"predictions.json",outputs)
    lock(ROOT/"results.json",dict(protocol=sha(ROOT/"protocol.json"),predictions=sha(ROOT/"predictions.json"),
         models={k:sha(ROOT/k/"train.json") for k in models if k.startswith("reader")}))


def run():
    ROOT.mkdir(exist_ok=True)
    groups,images=prepare()
    dev,views=dev_panel(DEV)
    lock(ROOT/"protocol.json",protocol())
    selection=read(PREV/"selection.json")
    indices,pos=selection["selected"],selection["positions"]
    m,p,a=setup()
    params=adapter_parameters(a)
    for v in params.values():
        v.requires_grad_(True)
    require({id(t) for t in m.parameters() if t.requires_grad}=={id(v) for v in params.values()},"Only LoRA")
    group=groups["train"]
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="cache-") as d:
        tmp=Path(d)
        store(m,p,a,group,images["train"],tmp,indices,pos)
        first=items(group,images["train"],indices[:2],pos)
        for seed in SEEDS:
            fit(m,p,a,tmp,len(indices)//2,seed,first)
        probe(m,p,a,group,images["train"],tmp,indices,pos,dev,views)


if __name__=="__main__":
    run()
