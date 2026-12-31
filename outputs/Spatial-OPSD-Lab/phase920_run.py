"""Compact row,column,digit pilot. No oracle destination or digit in the learning objective."""
from pathlib import Path
import random
import tempfile
import torch
from safetensors.torch import save_file
from phase916_run import (setup,prepare,tail,lp,adapter_parameters,set_adapter_mode,fingerprint,
    reload_adapter,lock,reverse_kl,init_dir,crop,OCR,generate)
from phase916_design import ROOT as OLD, read, sha, require, question
from phase915_run import prepare as dev_panel, DEV
from phase917_probe import cached
from phase97_probe import inputs
ROOT=OLD.parent/"phase920-dev"
ARMS=["coordinate","teacher","greedy"]


def query(path):
    return question(path).split(" What is the final")[0]+(
        " Read the handwritten digit in the final cell. Reply only with row,column,digit, "
        "three single digits separated by commas, no spaces.")


def predictions(m,saved):
    x,kw=saved
    decoder=m.model.language_model
    for layer in decoder.layers[-8:]:
        x=layer(x,**kw)
    return m.lm_head(decoder.norm(x)[:,-5:]).float().log_softmax(-1)


@torch.no_grad()
def cache(m,p,a,images,paths,ids,pos,tmp):
    set_adapter_mode(a,False)
    for j in range(60):
        jobs=[]
        teachers=[]
        labels=[]
        for i in ids[2*j:2*j+2]:
            z=pos[i]
            tok=p.tokenizer.encode(f"{z//5+1},{z%5+1},",add_special_tokens=False)
            require(len(tok)==4,"Prefix length")
            for v in (0,1):
                im=images[i,v]
                jobs.append((im,query(paths[i])))
                teachers.append((crop(im,z),OCR))
                labels.append(tok)
        xs=inputs(m,p,jobs)
        t=lp(m,p,teachers)
        expected=read(OLD/"teacher.json")[j*4:j*4+4]
        require(t.argmax(-1).tolist()==[r["teachers"]["T2"]["token"] for r in expected],"Reader drift")
        labels=torch.tensor(labels,device=m.device)
        xs["input_ids"]=torch.cat([xs["input_ids"],labels],dim=1)
        xs["attention_mask"]=torch.cat([xs["attention_mask"],torch.ones_like(labels)],dim=1)
        if "mm_token_type_ids" in xs:
            xs["mm_token_type_ids"]=torch.cat([xs["mm_token_type_ids"],torch.zeros_like(labels)],dim=1)
        captured=[]
        def hook(_,args,kw):
            captured.append((args[0].detach(),dict(kw)))
        h=m.model.language_model.layers[-8].register_forward_pre_hook(hook,with_kwargs=True)
        try:
            live=m(**xs,use_cache=False,logits_to_keep=5).logits.float().log_softmax(-1)
        finally:
            h.remove()
        require(torch.equal(live,predictions(m,captured[0])),"Replay")
        torch.save((captured[0],labels,t),tmp/f"{j}.pt")
        if j%20==0:
            print("prefix",j,flush=True)
    set_adapter_mode(a,True)
    return xs,teachers


@torch.no_grad()
def evaluate(m,p,dev,views,key):
    tasks=[(f"{i}-{v}",views[i,v],query(b["moves"])) for i,b in enumerate(dev) for v in range(3)]
    rows=generate(m,p,tasks,8)
    lock(ROOT/(key+".json"),rows)
    print(key,"generated",len(rows),flush=True)


def run():
    ROOT.mkdir(exist_ok=True)
    groups,ims=prepare()
    dev,views=dev_panel(DEV)
    selection=read(OLD/"selection.json")
    lock(ROOT/"protocol.json",dict(phase="development 913 only",code=sha(Path(__file__)),arms=ARMS,
        previous=sha(OLD/"protocol.json"),source=sha(OLD/"teacher.json"),selection=sha(OLD/"selection.json"),
        dev=sha(DEV/"manifest.json"),epochs=2,batch=4,lr=1e-4,weight_decay=0,clip=1.,
        target="CE on four frozen text planner prefix tokens r,c,; no digit labels; no EOS supervision",
        teacher="add full vocabulary reverse KL at digit with teacher prefix",
        greedy="add same KL only for fully greedy matching prefixes, no gradient on match mask",
        metric="greedy first five characters, strict EOS separate, no location input at inference"))
    m,p,a=setup()
    params=adapter_parameters(a)
    for v in params.values():
        v.requires_grad_(True)
    require({id(t) for t in m.parameters() if t.requires_grad}=={id(t) for t in params.values()},"LoRA")
    torch.manual_seed(913)
    with torch.no_grad():
        for layer in a.values():
            torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
            layer.lora_B.zero_()
    initial={k:v.detach().clone() for k,v in params.items()}
    require(fingerprint(params)==read(init_dir("913")/"plan.json")["initial"],"Initialization")
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="cache-") as folder:
        tmp=Path(folder)
        last,teachers=cache(m,p,a,ims["train"],groups["train"],selection["selected"],selection["positions"],tmp)
        evaluate(m,p,dev,views,"base")
        for arm in ARMS:
            with torch.no_grad():
                for k,v in params.items():
                    v.copy_(initial[k])
            opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.)
            rng=random.Random(913)
            logs=[]
            for epoch in range(2):
                order=list(range(60))
                rng.shuffle(order)
                for j in order:
                    x,y,t=cached(tmp/f"{j}.pt",m.device)
                    opt.zero_grad(set_to_none=True)
                    s=predictions(m,x)
                    ce=-s[:,:4].gather(-1,y.unsqueeze(-1)).squeeze(-1).mean(-1)
                    matched=(s[:,:4].detach().argmax(-1)==y).all(-1)
                    kl=reverse_kl(s[:,4],t)
                    require(not t.requires_grad and torch.isfinite(kl).all() and kl.min()>=-1e-5,"KL")
                    w={"teacher":1.,"coordinate":0.,"greedy":matched.float()}[arm]
                    loss=(ce+w*kl).mean()
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True).item()
                    require(norm>0,arm)
                    opt.step()
                    logs.append(dict(batch=j,ce=ce.tolist(),kl=kl.tolist(),match=matched.tolist(),loss=loss.item(),norm=norm))
                print(arm,epoch,sum(sum(t["match"]) for t in logs[-60:]),flush=True)
            with torch.no_grad():
                x,y,t=cached(tmp/"59.pt",m.device)
                live=m(**last,use_cache=False,logits_to_keep=5).logits.float().log_softmax(-1)
                require(torch.equal(live,predictions(m,x)),"Live replay")
                set_adapter_mode(a,False)
                drift=(lp(m,p,teachers)-t).abs().max().item()
                require(drift<=1e-6,arm)
                set_adapter_mode(a,True)
                state={k:v.detach().cpu().contiguous() for k,v in params.items()}
                file=ROOT/(arm+".safetensors")
                if not file.exists():
                    save_file(state,file)
                for v in params.values():
                    v.zero_()
                reload_adapter(a,file)
                require(all(torch.equal(state[k],v.cpu()) for k,v in params.items()),arm)
            lock(ROOT/(arm+"-steps.json"),logs)
            evaluate(m,p,dev,views,arm)
    lock(ROOT/"checks.json",{f.name:sha(f) for f in ROOT.iterdir() if f.is_file() and f.name!="checks.json"})


if __name__=="__main__":
    run()
