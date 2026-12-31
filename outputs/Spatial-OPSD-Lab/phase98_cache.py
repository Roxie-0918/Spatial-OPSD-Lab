"""Per-run temporary cache of only the frozen prefix. Require exact replay before fitting."""
import re
import time
import torch
from phase96_eval import require,read,PLAN,image_sha
from phase97_probe import lp,views
from phase9_route import transform,set_adapter_mode
from phase9_report import TRAIN
from phase9_data import grid_items
from phase98_design import SPEC


def data():
    orig=read(TRAIN/"split.json")
    used=set(orig["glyphs"]["eval"]+orig["glyphs"]["pilot"])
    glyphs=set()
    raw=[(r,im) for r,im in grid_items(914,120,True,used,glyphs) if r["task"]=="route"]
    require(set(orig["glyphs"]["train"])==glyphs,"Training glyphs")
    batches=[]
    for i in range(0,240,4):
        examples=[]
        for (rawrow,im),r in zip(raw[i:i+4],orig["train"][i:i+4],strict=True):
            require("gold" not in r and r["image_sha256"]==image_sha(im) and
                    rawrow["prompt"]==r["route"] and transform(r["route"])[0]==r["locate"],r["id"])
            y,x=map(int,re.search(r"row (\d), column (\d)",r["locate"]).groups())
            j=(y-1)*3+x-1
            require(j in (0,2,6,8),"No corner")
            places=[j,j//3*3+2-j%3,6-j//3*3+j%3,8-j]
            examples.append((r,im,places))
        batches.append(examples)
    require(len(raw)==len(orig["train"])==240 and len(batches)==SPEC["steps"],"Batch count")
    return batches


def tail(m,saved):
    x,kw=saved
    decoder=m.model.language_model
    for layer in decoder.layers[-PLAN["lora"]["last_layers"]:]:
        x=layer(x,**kw)
    return m.lm_head(decoder.norm(x)[:,-1:])[:,0].float().log_softmax(-1)


@torch.no_grad()
def capture(m,p,items):
    captured=[]
    def remember(module,args,kw):
        require(len(args)==1 and kw.get("cache") is None,"Prefix with mutable cache")
        captured.append((args[0].detach(),dict(kw)))
    handle=m.model.language_model.layers[-8].register_forward_pre_hook(remember,with_kwargs=True)
    try:
        result=lp(m,p,items)
    finally:
        handle.remove()
    require(len(captured)==1 and torch.equal(result,tail(m,captured[0])),"Frozen prefix replay mismatch")
    return captured[0]


def prepare_batch(batch):
    items=[views(im,r["route"],pos) for r,im,pos in batch]
    return [v[0] for v in items],[y for v in items for y in v[1:]],[(im,r["locate"]) for r,im,_ in batch]


@torch.no_grad()
def cache(m,p,a,batches,tmp):
    set_adapter_mode(a,False)
    start=time.monotonic()
    for j,batch in enumerate(batches):
        normal,probe,teacher=prepare_batch(batch)
        payload=(capture(m,p,normal),capture(m,p,probe),lp(m,p,teacher))
        torch.save(payload,tmp/f"{j}.pt")
        if j%10==0 or j==59:
            print("cached",j+1,round(time.monotonic()-start,2),flush=True)
    set_adapter_mode(a,True)


def fetch(tmp,j,device):
    return torch.load(tmp/f"{j}.pt",map_location=device,weights_only=True)


@torch.no_grad()
def verify_live(m,p,a,batch,path):
    normal,probe,teacher=prepare_batch(batch)
    x,g,t=fetch(path,0,m.device)
    set_adapter_mode(a,False)
    drift=(t-lp(m,p,teacher)).abs().max().item()
    set_adapter_mode(a,True)
    require(drift<=1e-6 and torch.equal(lp(m,p,normal),tail(m,x)) and
            torch.equal(lp(m,p,probe),tail(m,g)),"Updated cache or teacher drift")
    return drift
