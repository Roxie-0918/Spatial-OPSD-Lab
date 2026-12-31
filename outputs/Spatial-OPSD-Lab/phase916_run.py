"""Single-position transfer, four matched teachers. No digit labels in fitting."""
import random
import tempfile
import time
import torch
from safetensors.torch import save_file
from phase916_design import (ROOT,ARMS,SEEDS,SPECS,read,sha,require,paths,prior,layouts,select_plans,spec,
                             question,direct,locate,OCR,endpoint,verified)
from phase915_run import pool, render, image_sha, crop, setup, generate, lock, done, record
from phase96_eval import (PLAN,adapter_parameters,prior as init_dir,fingerprint,reload_adapter,
                          set_adapter_mode,select)
from phase97_probe import lp
from phase98_cache import tail
from train_opsd_smoke import reverse_kl


def prepare():
    ROOT.mkdir(exist_ok=True)
    excluded=prior()
    images={}
    groups=paths()
    for name,group in groups.items():
        draw,keys=pool(SPECS[name][0]+20,excluded)
        manifest=[]
        images[name]={}
        for b in layouts(name,group):
            j=b["target"]
            tiles=[draw(int(d)) for d in b["digits"]]
            views=[render(5,tiles)]
            for z,field in [(j,"new")]+([] if name=="train" else [(24-j,"control")]):
                changed=tiles.copy()
                changed[z]=draw(int(b[field]))
                views.append(render(5,changed))
            # Keep the training export free of digits and answer fields.
            row=dict(id=b["id"],moves=b["moves"],images=list(map(image_sha,views)))
            if name=="test":
                row.update(b)
            manifest.append(row)
            for v,im in enumerate(views):
                images[name][b["id"],v]=im
        require(len(set(keys))==len(group)*(26 if name=="train" else 27) and not excluded.intersection(keys),name)
        excluded.update(keys)
        lock(ROOT/(name+".json"),dict(boards=manifest,glyphs=keys))
    lock(ROOT/"protocol.json",spec())
    return groups,images


def plan(m,p,a,group):
    set_adapter_mode(a,False)
    # Every batch is independently recoverable after an interruption.
    out=[]
    for start in range(0,len(group),8):
        name=f"planner-{start:03d}"
        if not done(ROOT,name,"base"):
            t=time.monotonic()
            with torch.inference_mode():
                rows=generate(m,p,[(f"plan-{i}",None,question(group[i]))
                                    for i in range(start,min(start+8,len(group)))],512)
            record(ROOT,name,"base",rows,t)
        out.extend(verified(ROOT,name,"base"))
    selected,pos=select_plans(out,group)
    lock(ROOT/"selection.json",dict(selected=selected,positions=pos,
         planner=[sha(ROOT/f"planner-{j:03d}.csv") for j in range(0,len(group),8)]))
    print("valid",sum(x is not None for x in pos),"selected",len(selected),flush=True)
    return selected,pos


def items(group,images,idx,pos):
    result={"student":[], **{k:[] for k in ARMS}}
    for i in idx:
        path=group[i]
        actual=endpoint(5,path)
        pred=pos[i]
        require(pred is not None,"Invalid path in fit")
        for v in (0,1):
            im=images[i,v]
            result["student"].append((im,direct(path)))
            result["T0"].append((im,locate(actual)))
            result["T1"].append((im,locate(pred)))
            result["T2"].append((crop(im,pred),OCR))
            result["T3"].append((crop(im,actual),OCR))
    return result


@torch.no_grad()
def prefix(m,p,inputs):
    saved=[]
    def hook(layer,args,kwargs):
        require(len(args)==1 and kwargs.get("cache") is None,"Mutable cache")
        saved.append((args[0].detach(),dict(kwargs)))
    cut=-PLAN["lora"]["last_layers"]
    handle=m.model.language_model.layers[cut].register_forward_pre_hook(hook,with_kwargs=True)
    try:
        live=lp(m,p,inputs)
    finally:
        handle.remove()
    require(len(saved)==1 and torch.equal(live,tail(m,saved[0])),"Replay")
    return saved[0]


@torch.no_grad()
def cache(m,p,a,group,images,selected,pos,tmp):
    set_adapter_mode(a,False)
    logs=[]
    for j in range(0,len(selected),2):
        idx=selected[j:j+2]
        batch=items(group,images,idx,pos)
        frozen=prefix(m,p,batch["student"])
        teachers={k:lp(m,p,batch[k]) for k in ARMS}
        require(all(t.shape[0]==4 and torch.isfinite(t).all() for t in teachers.values()),"Teacher")
        torch.save((frozen,teachers),tmp/f"{j//2}.pt")
        for n in range(4):
            logs.append(dict(id=idx[n//2],view=n%2,
                teachers={k:dict(token=int(t[n].argmax()),confidence=float(t[n].max().exp()),
                                 image=image_sha(batch[k][n][0])) for k,t in teachers.items()}))
        if j%20==0:
            print("cached",j+2,flush=True)
    lock(ROOT/"teacher.json",logs)
    set_adapter_mode(a,True)


def fetch(tmp,j,m):
    return torch.load(tmp/f"{j}.pt",map_location=m.device,weights_only=True)


@torch.no_grad()
def verify(m,p,a,first,tmp):
    x,teachers=fetch(tmp,0,m)
    require(torch.equal(lp(m,p,first["student"]),tail(m,x)),"Live student drift")
    set_adapter_mode(a,False)
    drift=max((lp(m,p,first[k])-teachers[k]).abs().max().item() for k in ARMS)
    require(drift<=1e-6,"Frozen teacher drift")
    set_adapter_mode(a,True)
    return drift


def fit(m,p,a,params,initial,arm,seed,tmp,n,first):
    name=arm+"-"+seed
    out=ROOT/name
    out.mkdir(exist_ok=True)
    file=out/"adapter.safetensors"
    inputs=dict(protocol=sha(ROOT/"protocol.json"),selection=sha(ROOT/"selection.json"),
                teacher=sha(ROOT/"teacher.json"),initial=read(init_dir(seed)/"plan.json")["initial"])
    if (out/"train.json").exists():
        meta=read(out/"train.json")
        require(meta["inputs"]==inputs and sha(file)==meta["adapter"] and
                sha(out/"steps.json")==meta["steps"],name)
        return
    with torch.no_grad():
        for key,v in params.items():
            v.copy_(initial[key])
    require(fingerprint(params)==inputs["initial"],"Initialization mismatch")
    order=list(range(n))
    random.Random(int(seed)).shuffle(order)
    opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.)
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    logs=[]
    for step,j in enumerate(order,1):
        x,teachers=fetch(tmp,j,m)
        teacher=teachers[arm]
        opt.zero_grad(set_to_none=True)
        s=tail(m,x)
        kl=reverse_kl(s,teacher)
        require(not teacher.requires_grad and kl.shape==(4,) and torch.isfinite(kl).all()
                and kl.min().item()>=-1e-5,"Invalid KL")
        loss=kl.mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True).item()
        require(norm>0 and all(t.grad is not None for t in params.values()),"Gradients")
        opt.step()
        logs.append(dict(step=step,batch=j,loss=loss.item(),kl=kl.tolist(),norm=norm,
                         tokens=s.detach().argmax(-1).tolist()))
        if step==1 or step%20==0:
            print(name,step,round(loss.item(),5),flush=True)
    require({int(d["step"].item()) for d in opt.state.values()}=={n},"Updates")
    require(all(t.grad is None for t in m.parameters() if not t.requires_grad),"Frozen gradient")
    drift=verify(m,p,a,first,tmp)
    state={k:t.detach().contiguous().cpu() for k,t in params.items()}
    require(all(torch.isfinite(v).all() for v in state.values()) and fingerprint(params)!=inputs["initial"],name)
    lock(out/"steps.json",logs)
    if not file.exists():
        save_file(state,file)
    with torch.no_grad():
        for v in params.values():
            v.zero_()
    reload_adapter(a,file)
    require(all(torch.equal(state[k],v.cpu()) for k,v in params.items()),"Reload")
    lock(out/"train.json",dict(inputs=inputs,weights=fingerprint(params),adapter=sha(file),
              steps=sha(out/"steps.json"),drift=drift,seconds=time.monotonic()-start,
              peak=torch.cuda.max_memory_allocated()/2**30))


@torch.inference_mode()
def evaluate(m,p,a,group,images):
    for key in spec()["models"]:
        w=select(a,key,ROOT/key)
        if done(ROOT,key,w):
            continue
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        tasks=[(f"{i}-{v}",im,direct(group[i])) for (i,v),im in images.items()]
        out=generate(m,p,tasks,6)
        record(ROOT,key,w,out,start)


def run():
    groups,images=prepare()
    require(PLAN["lora"]==dict(rank=8,alpha=16,last_layers=8),"Adapter spec")
    m,p,a=setup()
    selected,pos=plan(m,p,a,groups["train"])
    params=adapter_parameters(a)
    for v in params.values():
        v.requires_grad_(True)
    require({id(v) for v in params.values()}=={id(v) for v in m.parameters() if v.requires_grad},"Only LoRA")
    if not all((ROOT/k/"train.json").exists() for k in spec()["models"][1:]):
        with tempfile.TemporaryDirectory(dir=ROOT,prefix="prefix-") as temp:
            from pathlib import Path
            tmp=Path(temp)
            cache(m,p,a,groups["train"],images["train"],selected,pos,tmp)
            first=items(groups["train"],images["train"],selected[:2],pos)
            for seed in SEEDS:
                torch.manual_seed(int(seed))
                with torch.no_grad():
                    for layer in a.values():
                        torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
                        layer.lora_B.zero_()
                initial={k:t.detach().clone() for k,t in params.items()}
                for arm in ARMS:
                    fit(m,p,a,params,initial,arm,seed,tmp,len(selected)//2,first)
    evaluate(m,p,a,groups["test"],images["test"])


if __name__=="__main__":
    run()
