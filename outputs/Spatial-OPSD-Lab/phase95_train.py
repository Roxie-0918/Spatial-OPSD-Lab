"""Phase 9.5. Matched 120-step on-policy runs, fresh adapters, no answer labels."""
import random
import time
from pathlib import Path
import torch
from phase95_data import ROOT,ARMS,SEEDS,training,LAB,sha,read,require,TRAIN,swap,endpoint
from phase92_train import prior
from phase9_route import (PLAN,load_base,attach_adapters,adapter_parameters,set_adapter_mode,
                          SOURCE,fingerprint,save_json,build_inputs,sample,optimize_batch,checkpoint)


def lock(path,data):
    if not path.exists():
        save_json(path,data)
    require(read(path)==data,"Changed "+str(path))


@torch.no_grad()
def gates(records,examples,model,proc,adapters):
    # Total variation on full-vocabulary teacher next-token distributions.
    # A target swap should matter more than moving two irrelevant cells.
    set_adapter_mode(adapters,False)
    rows=[]
    for i,r in enumerate(records):
        n=r["size"]
        pair=examples[2*i:2*i+2]
        moves=r["moves"]*(2 if r["outer"] else 1)
        dest=endpoint(n,moves)
        left,right=[j for j in range(n*n) if j//n==n//2 and j%n in (0,n-1)]
        require(dest not in (left,right),"Probe changes target")
        images=[im for _,im in pair]
        images.extend([swap(im,left,right,n) for im in images])
        question=pair[0][0]["locate"]
        # All four prompts and image dimensions coincide.
        msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":question}]}]
        text=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        x=proc(text=[text]*4,images=images,return_tensors="pt").to(model.device)
        p=model(**x,use_cache=False,logits_to_keep=1).logits[:,-1].float().softmax(-1)
        tv=lambda j,k: (p[j]-p[k]).abs().sum().item()/2
        target=tv(0,1)
        nuisance=(tv(0,2)+tv(1,3))/2
        rows.append(dict(pair=i,target=target,nuisance=nuisance,raw=0.25+max(0.,target-nuisance)))
    # Normalize within each stratum to keep effective exposure by size and goal.
    for n,outer in [(3,False),(5,True),(5,False)]:
        part=[v for v,r in zip(rows,records,strict=True) if (n,outer)==(r["size"],r["outer"])]
        avg=sum(v["raw"] for v in part)/len(part)
        for v in part:
            v["scale"]=v["raw"]/avg
    set_adapter_mode(adapters,True)
    return rows


def fit(arm,seed,data,manifest,model,proc,adapters,params,initial,gate):
    out=ROOT/f"{arm}-{seed}"
    if (out/"train.json").exists():
        require(read(out/"train.json")["protocol"]==sha(ROOT/"protocol.json"),"Protocol")
        return
    out.mkdir(exist_ok=True)
    require(not (out/"adapter.safetensors").exists(),"Unverified checkpoint")
    with torch.no_grad():
        for name,p in params.items():
            p.copy_(initial[name])
    seed_plan=read(prior(seed)/"plan.json")
    start=fingerprint(params)
    require(start==seed_plan["initial"] and all(seed_plan[k]==v for k,v in PLAN.items() if k!="seed"),"Initialization")
    opt=torch.optim.AdamW(params.values(),lr=PLAN["lr"],weight_decay=0)
    order=list(range(120))
    random.Random(int(seed)).shuffle(order)
    history=[]
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step,i in enumerate(order,1):
        batch=sample(model,proc,adapters,data[2*i:2*i+2])
        scale=gate[i]["scale"] if arm=="D" else 1.
        # Both answers share one pair weight. Scale gradients before norm clipping;
        # normalizing by sum of weights within this single pair would cancel it.
        hooks=[p.register_hook(lambda g,alpha=scale:g*alpha) for p in params.values()] if arm=="D" else []
        try:
            loss,grad,n,current=optimize_batch(batch,model,adapters,params,opt,())
        finally:
            for h in hooks:
                h.remove()
        if step==1:
            anchor=current
        history.append(dict(step=step,pair=i,loss=loss,scale=scale,grad_norm=grad,tokens=n,
                            rollouts=[x[3] for x in batch]))
        del batch
        if step==1 or step%30==0:
            print(arm,seed,step,round(loss,4),round(time.monotonic()-t,1),flush=True)
            save_json(out/"steps.json",history)
    drift=checkpoint(out/"adapter.safetensors",model,adapters,params,anchor)
    require({int(x["step"].item()) for x in opt.state.values()}=={120},"AdamW")
    save_json(out/"train.json",dict(arm=arm,seed=seed,initial=start,weights=fingerprint(params),drift=drift,
              steps=sha(out/"steps.json"),protocol=sha(ROOT/"protocol.json"),gate=sha(ROOT/"gate.json") if gate else None,
              seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()/2**30))


def run():
    ROOT.mkdir(exist_ok=True)
    groups,manifest=training()
    lock(ROOT/"train-split.json",manifest)
    lock(ROOT/"protocol.json",dict(plan=PLAN,seeds=list(SEEDS),split=sha(ROOT/"train-split.json"),
         A="previous 120 3x3 pairs",B="60 core and 60 embedded two-step",C="60 core, 30 embedded, 30 outer",
         D="C with normalized teacher TV target minus nuisance gate before clipping; floor .25",
         primary="5x5 inner pair accuracy and incorrect outer following, D minus C",
         secondary="B minus A and C minus B; 3x3 retention, detour and 5x5 outer pairs",
         test_seed=9507,test_pairs=40,selection="final only; no tuning",
         scripts={n:sha(LAB/n) for n in ["phase95_data.py","phase95_train.py","phase9_route.py",
                     "train_opsd_pilot.py","train_opsd_smoke.py","phase94_grids.py"]}))
    model,proc=load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side="left"
    for j,seed in enumerate(SEEDS):
        torch.manual_seed(int(seed))
        if j==0:
            adapters=attach_adapters(model,**PLAN["lora"])
            params=adapter_parameters(adapters)
            require({id(v) for v in params.values()}=={id(v) for v in model.parameters() if v.requires_grad},"LoRA only")
        else:
            with torch.no_grad():
                for layer in adapters.values():
                    torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
                    layer.lora_B.zero_()
        initial={k:p.detach().clone() for k,p in params.items()}
        require(fingerprint(params)==read(prior(seed)/"plan.json")["initial"],seed)
        if j==0:
            if not (ROOT/"gate.json").exists():
                print("Teacher counterfactual probe",flush=True)
                save_json(ROOT/"gate.json",gates(manifest["rows"],groups["C"],model,proc,adapters))
            weights=read(ROOT/"gate.json")
        for arm in ("B","C","D"):
            fit(arm,seed,groups["B" if arm=="B" else "C"],manifest,model,proc,adapters,params,initial,
                weights if arm=="D" else None)


if __name__=="__main__":
    run()
