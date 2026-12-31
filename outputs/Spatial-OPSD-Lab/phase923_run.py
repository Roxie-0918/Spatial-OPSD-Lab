"""Current student prefix, fixed predicted crop versus prefix-matched crop."""
import random
from pathlib import Path
import torch
from safetensors.torch import save_file
from phase916_run import (setup,prepare,lp,adapter_parameters,set_adapter_mode,fingerprint,
                          reload_adapter,lock,reverse_kl,crop,OCR,generate)
from phase916_design import ROOT as TRAIN, read,sha,require
from phase915_run import prepare as dev_panel, DEV
from phase920_run import ROOT as WARM,query
from phase97_probe import inputs
from phase912_run import gen

ROOT=TRAIN.parent/"phase923-prefix"
ARMS=["coordinate","fixed","aligned"]


def tokens(p,z):
    ids=p.tokenizer.encode(f"{z//5+1},{z%5+1},",add_special_tokens=False)
    require(len(ids)==4,"Four-token prefix")
    return ids


def extend(xs,extra):
    data=dict(xs)
    for key,value in [("input_ids",extra),("attention_mask",torch.ones_like(extra)),
                      ("mm_token_type_ids",torch.zeros_like(extra))]:
        if key in data:
            data[key]=torch.cat([data[key],value],1)
    return data


@torch.no_grad()
def assess(m,p,dev,views,name):
    jobs=[(f"{i}-{v}",im,query(dev[i]["moves"])) for (i,v),im in views.items()]
    raw=generate(m,p,jobs,8)
    # Forced-prefix test is a separate diagnostic and never used for fitting.
    forced=[]
    for start in range(0,len(jobs),4):
        part=jobs[start:start+4]
        xs=inputs(m,p,[(im,q) for _,im,q in part])
        y=torch.tensor([tokens(p,dev[(start+j)//3]["target"]) for j in range(len(part))],device=m.device)
        logits=m(**extend(xs,y),use_cache=False,logits_to_keep=1).logits
        forced.extend(logits[:,-1].argmax(-1).tolist())
    lock(ROOT/(name+".json"),dict(raw=raw,forced=forced))
    print(name,"eval",len(raw),flush=True)


def update(m,p,a,params,opt,rows,lookup,arm):
    xs=inputs(m,p,[(im,q) for im,q,z in rows])
    y=torch.tensor([tokens(p,z) for im,q,z in rows],device=m.device)
    with torch.no_grad():
        n=xs["input_ids"].shape[1]
        generated=m.generate(**xs,generation_config=gen(m,4))[:,n:]
        generated=torch.nn.functional.pad(generated,(0,4-generated.shape[1]),value=p.tokenizer.pad_token_id)
        pos=[lookup.get(tuple(seq)) for seq in generated.tolist()]
        valid=torch.tensor([z is not None for z in pos],device=m.device)
        # Invalid outputs get prefix supervision only. A dummy image keeps teacher batch shape fixed.
        cells=[(crop(im,(student if arm=="aligned" else teacher)) if student is not None else crop(im,0),OCR)
               for (im,q,teacher),student in zip(rows,pos,strict=True)]
        set_adapter_mode(a,False)
        teacher_lp=lp(m,p,cells)
        set_adapter_mode(a,True)
    opt.zero_grad(set_to_none=True)
    logits=m(**extend(xs,y),use_cache=False,logits_to_keep=5).logits[:,:4].float().log_softmax(-1)
    ce=-logits.gather(-1,y.unsqueeze(-1)).squeeze(-1).mean(-1)
    require(torch.isfinite(ce).all(),"CE")
    ce.mean().backward()
    del logits
    # This forward uses the exact four tokens sampled greedily above, before the optimizer step.
    s=m(**extend(xs,generated),use_cache=False,logits_to_keep=1).logits[:,-1].float().log_softmax(-1)
    kl=reverse_kl(s,teacher_lp)
    require(not teacher_lp.requires_grad and torch.isfinite(kl).all() and kl.min()>=-1e-5,"KL")
    if arm!="coordinate":
        (valid*kl).mean().backward()
    norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True).item()
    require(norm>0 and all(v.grad is not None for v in params.values()),"Grad")
    opt.step()
    return dict(generated=generated.tolist(),student=pos,teacher=[z for im,q,z in rows],
                ce=ce.detach().tolist(),kl=kl.detach().tolist(),norm=norm)


def run():
    ROOT.mkdir(exist_ok=True)
    paths,images=prepare()
    dev,views=dev_panel(DEV)
    data=read(TRAIN/"selection.json")
    ids,pos=data["selected"],data["positions"]
    warm=WARM/"coordinate.safetensors"
    require(sha(warm)==read(WARM/"checks.json")[warm.name],"Initializer")
    lock(ROOT/"protocol.json",dict(code=sha(Path(__file__)),warm=sha(warm),selection=sha(TRAIN/"selection.json"),
        train=sha(TRAIN/"train.json"),dev=sha(DEV/"manifest.json"),prior=sha(WARM/"protocol.json"),
        arms=ARMS,seed=913,epochs=1,lr=1e-4,clip=1.,weight_decay=0.,batch=4,
        objective="all: CE frozen predicted prefix; fixed and aligned: add reverse KL on student-generated prefix",
        mask="greedy 4 tokens r,c, only; invalid KL zero; no fallback; no target digits",
        scoring="9.15 development only, 5 leading characters and exact format with EOS; separate oracle forced prefix"))
    m,p,a=setup()
    params=adapter_parameters(a)
    for v in params.values():
        v.requires_grad_(True)
    require({id(v) for v in params.values()}=={id(t) for t in m.parameters() if t.requires_grad},"LoRA only")
    lookup={tuple(tokens(p,z)):z for z in range(25)}
    lock(ROOT/"tokens.json",[tokens(p,z) for z in range(25)])
    order=list(range(60))
    random.Random(913).shuffle(order)
    anchor=[(crop(images["train"][i,v],pos[i]),OCR) for i in ids[:2] for v in range(2)]
    with torch.no_grad():
        set_adapter_mode(a,False)
        ref=lp(m,p,anchor)
        set_adapter_mode(a,True)
        reload_adapter(a,warm)
        initial=fingerprint(params)
        assess(m,p,dev,views,"warm")
    for arm in ARMS:
        with torch.no_grad():
            reload_adapter(a,warm)
        require(fingerprint(params)==initial,arm)
        opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.)
        logs=[]
        torch.cuda.reset_peak_memory_stats()
        for step,j in enumerate(order,1):
            rows=[(images["train"][i,v],query(paths["train"][i]),pos[i]) for i in ids[2*j:2*j+2] for v in range(2)]
            logs.append(dict(batch=j,**update(m,p,a,params,opt,rows,lookup,arm)))
            if step==1 or step%20==0:
                print(arm,step,flush=True)
        require(all(t.grad is None for t in m.parameters() if not t.requires_grad),"Base gradient")
        require({int(x["step"].item()) for x in opt.state.values()}=={60},"Updates")
        with torch.no_grad():
            set_adapter_mode(a,False)
            drift=(lp(m,p,anchor)-ref).abs().max().item()
            require(drift<=1e-6,"Teacher drift")
            set_adapter_mode(a,True)
            state={k:v.detach().cpu().contiguous() for k,v in params.items()}
            require(fingerprint(params)!=initial and all(torch.isfinite(t).all() for t in state.values()),arm)
            f=ROOT/(arm+".safetensors")
            if not f.exists():
                save_file(state,f)
            for v in params.values():
                v.zero_()
            reload_adapter(a,f)
            require(all(torch.equal(state[k],v.cpu()) for k,v in params.items()),arm)
        lock(ROOT/(arm+"-steps.json"),dict(initial=initial,drift=drift,steps=logs,
            adapter=sha(f),peak=torch.cuda.max_memory_allocated()/2**30))
        assess(m,p,dev,views,arm)
    lock(ROOT/"checks.json",{f.name:sha(f) for f in ROOT.glob("*.json") if f.name!="checks.json"})


if __name__=="__main__":
    run()
