"""Locked, disjoint 3x3 panels. Unrestricted greedy generation, no answer labels in prompts."""
import random
import time
from pathlib import Path
import torch
from transformers import GenerationConfig
from phase95_data import (ROOT as OLD, excluded, pool, render, image_sha, question, LAB,
                          sha, read, require, SEEDS)
from phase9_route import (PLAN,SOURCE,load_base,attach_adapters,adapter_parameters,
                          fingerprint,reload_adapter,set_adapter_mode,save_json,predict)
from phase92_train import prior
from phase9_report import R,csv_text
from phase95_train import lock

ROOT=R/"phase96-01"
MODELS=["base"]+[a+"-"+s for s in SEEDS for a in ("original","dual")]
PANELS={"confirm":(9601,80),"dev":(9701,40),"test":(9801,80)}
VIEWS=("original","target","row","column","opposite")


def panels():
    used=excluded().union(read(OLD/"train-split.json")["new_glyphs"],read(OLD/"test.json")["glyphs"])
    require(len(used)==7200,"Prior glyphs")
    ROOT.mkdir(exist_ok=True)
    result={}
    for name,(seed,n) in PANELS.items():
        rng=random.Random(seed)
        draw,keys=pool(False,seed,used)
        records=[]
        jobs=[]
        for i in range(n):
            if i%10==0:
                perm=rng.sample(range(10),10)
                shifts=rng.sample(range(10),10)
            j=shifts[i%10]
            digits=perm[j:]+perm[:j]
            pos=(0,2,6,8)[i*4//n]
            places=[pos,pos//3*3+2-pos%3,6-pos//3*3+pos%3,8-pos]
            h="right" if pos%3 else "left"
            v="down" if pos//3 else "up"
            tiles=[draw(d) for d in digits]
            images=[render(3,tiles[:9])]
            for p in places:
                images.append(render(3,[tiles[9] if k==p else tiles[k] for k in range(9)]))
            record=dict(id=i,grid="".join(map(str,digits[:9])),new=str(digits[9]),places=places,
                        images=list(map(image_sha,images)))
            records.append(record)
            for order,moves in (("H",[h,v]),("V",[v,h])):
                for view,img in zip(VIEWS,images,strict=True):
                    jobs.append((i,order,view,img,question(3,moves,False)))
        require(len(set(keys))==n*10 and not used.intersection(keys),"Overlap")
        used.update(keys)
        lock(ROOT/(name+".json"),dict(seed=seed,glyphs=keys,records=records))
        result[name]=jobs
    lock(ROOT/"protocol.json",dict(models=MODELS,views=list(VIEWS),batch=10,limit=6,
         primary="dual row-follow H minus V on upper-right and lower-left; average seeds within board, stratify by target",
         bootstrap=5000,seed=9612,panels={s:sha(ROOT/(s+".json")) for s in PANELS},
         code={f:sha(LAB/f) for f in ("phase96_eval.py","phase95_data.py","phase94_grids.py","phase9_infer.py","train_opsd_smoke.py")}))
    return result


def setup():
    m,p=load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    p.tokenizer.padding_side="left"
    a=attach_adapters(m,**PLAN["lora"])
    m.requires_grad_(False)
    m.eval()
    return m,p,a


def select(a,key,folder=None):
    if key=="base":
        set_adapter_mode(a,False)
        return "base"
    arm,seed=key.split("-")
    if folder is None:
        folder=prior(seed) if arm=="original" else R/"phase93-01"/seed
    reload_adapter(a,folder/"adapter.safetensors")
    set_adapter_mode(a,True)
    w=fingerprint(adapter_parameters(a))
    require(w==read(folder/"train.json")["weights"],key)
    return w


def done(folder,key,weights):
    path=folder/(key+".csv")
    meta=path.with_suffix(".json")
    if not meta.exists():
        return False
    rec=read(meta)
    require(rec["csv"]==sha(path) and rec["protocol"]==sha(folder/"protocol.json") and rec["weights"]==weights,key)
    return True


def record(folder,key,weights,rows,t):
    path=folder/(key+".csv")
    raw=csv_text(rows).encode("utf8")
    require(not path.exists() or path.read_bytes()==raw,key)
    path.write_bytes(raw)
    seconds=round(time.monotonic()-t,2)
    lock(path.with_suffix(".json"),dict(protocol=sha(folder/"protocol.json"),csv=sha(path),weights=weights,
         seconds=seconds,peak=torch.cuda.max_memory_allocated()/2**30))
    print(key,len(rows),seconds,flush=True)


@torch.inference_mode()
def evaluate(folder,key,w,model,proc,jobs):
    if done(folder,key,w):
        return
    t=time.monotonic()
    cfg=GenerationConfig(do_sample=False,max_new_tokens=6,eos_token_id=model.generation_config.eos_token_id,
                         pad_token_id=model.generation_config.pad_token_id)
    rows=[]
    for j in range(0,len(jobs),10):
        part=jobs[j:j+10]
        out=predict(model,proc,cfg,[(img,q) for _,_,_,img,q in part])
        rows.extend(dict(id=i,order=o,view=v,raw=y) for (i,o,v,_,_),y in zip(part,out,strict=True))
        if j==0:
            print(key,"first batch",out,flush=True)
    record(folder,key,w,rows,t)


if __name__=="__main__":
    jobs=panels()["confirm"]
    model,proc,adapters=setup()
    for key in MODELS:
        evaluate(ROOT,key,select(adapters,key),model,proc,jobs)
