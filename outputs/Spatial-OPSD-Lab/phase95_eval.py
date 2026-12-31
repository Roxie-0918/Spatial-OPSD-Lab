"""Fixed evaluation protocol: intervention, retention, same-target detour, and direct readout."""
import random
import time
from pathlib import Path
import torch
from transformers import GenerationConfig
from phase95_data import (ROOT,SEEDS,ARMS,excluded,pool,endpoint,question,render,swap,tile,
                          image_sha,read,require,sha)
from phase94_grids import OPP
from phase95_train import lock
from phase92_train import prior
from phase9_route import (PLAN,SOURCE,load_base,attach_adapters,adapter_parameters,set_adapter_mode,
                          fingerprint,reload_adapter,predict,save_json)
from phase9_report import csv_text


def prepare():
    spec=read(ROOT/"protocol.json")
    old=excluded().union(read(ROOT/"train-split.json")["new_glyphs"])
    require(len(old)==6200,"Split")
    draw,glyphs=pool(False,spec["test_seed"],old)
    rng=random.Random(spec["test_seed"])
    orders=[]
    for _ in range(spec["test_pairs"]//10):
        perm=rng.sample(range(10),10)
        orders.extend(perm[i:]+perm[:i] for i in range(10))
    rng.shuffle(orders)
    records=[]
    jobs=[]
    for i,order in enumerate(orders):
        u="up" if i%4<2 else "down"
        w="left" if i%2==0 else "right"
        if i%8>=4:
            u,w=w,u
        moves=[u,w]
        inner=endpoint(5,moves)
        far=endpoint(5,moves*2)
        other=far+4 if far%5==0 else far-4
        digits=[rng.randrange(10) for _ in range(25)]
        # Keep the central nine distinct, and the six manipulated digits distinct.
        middle=[6,7,8,11,12,13,16,17,18]
        for j,d in zip([inner,24-inner,far,24-far,other,24-other],order[:6],strict=True):
            digits[j]=d
        rest=rng.sample(order[2:],7)
        for j in middle:
            if j not in (inner,24-inner):
                digits[j]=rest.pop()
        positions={"inner":inner,"outer":far,"other":other}
        tiles=[draw(d) for d in digits]
        grids={}
        images={}
        for var,j in dict(initial=12,**positions).items():
            cells=list(range(25))
            cells[j],cells[24-j]=cells[24-j],cells[j]
            images[var]=render(5,[tiles[x] for x in cells])
            grids[var]="".join(str(digits[x]) for x in cells)
        for var in ("initial","inner"):
            images["core-"+var]=render(3,[tile(images[var],x,5) for x in middle])
            grids["core-"+var]="".join(grids[var][x] for x in middle)
        for task,route,views,direct in (
          ("core",moves,("core-initial","core-inner"),False),
          ("short",moves,("initial","inner","outer","other"),False),
          ("detour",[OPP[u],w,u,u],("initial","inner"),False),
          ("far",moves*2,("initial","outer"),False),
          ("direct",moves,("initial","inner"),True)):
            n=3 if task=="core" else 5
            q=question(n,route,direct)
            pos=endpoint(n,route)
            for var in views:
                uid=f"{i:02d}-{task}-{var}"
                img=images[var]
                jobs.append((uid,img,q))
                records.append(dict(id=uid,pair=i,task=task,var=var,moves=route,grid=grids[var],
                                    pos=pos,outer=far,gold=grids[var][pos],prompt=q,image=image_sha(img)))
    require(len(jobs)==480 and len(set(glyphs))==1000,"Test size")
    lock(ROOT/"test.json",dict(records=records,glyphs=glyphs,script=sha(Path(__file__)),
                               protocol=sha(ROOT/"protocol.json"),limit=6,batch=8))
    return sorted(jobs,key=lambda x:x[1].width)


@torch.inference_mode()
def run():
    jobs=prepare()
    model,proc=load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side="left"
    adapters=attach_adapters(model,**PLAN["lora"])
    model.requires_grad_(False)
    model.eval()
    cfg=GenerationConfig(do_sample=False,max_new_tokens=6,eos_token_id=model.generation_config.eos_token_id,
                         pad_token_id=model.generation_config.pad_token_id)
    for key in ["base"]+[a+"-"+s for s in SEEDS for a in ARMS]:
        src=prior(key[2:]) if key.startswith("A-") else ROOT/key
        out=ROOT/f"scores-{key}.csv"
        meta=out.with_suffix(".json")
        if meta.exists():
            require(sha(out)==read(meta)["csv"] and sha(ROOT/"test.json")==read(meta)["test"],key)
            continue
        t=time.monotonic()
        weight="base"
        if key!="base":
            reload_adapter(adapters,src/"adapter.safetensors")
            weight=fingerprint(adapter_parameters(adapters))
            require(weight==read(src/"train.json")["weights"],key)
        set_adapter_mode(adapters,key!="base")
        rows=[]
        for j in range(0,len(jobs),8):
            part=jobs[j:j+8]
            answers=predict(model,proc,cfg,[(im,q) for uid,im,q in part])
            rows.extend(dict(id=uid,raw=ans) for (uid,_,_),ans in zip(part,answers,strict=True))
        content=csv_text(rows).encode("utf-8")
        require(not out.exists() or out.read_bytes()==content,"Refuse to replace results")
        out.write_bytes(content)
        save_json(meta,dict(csv=sha(out),test=sha(ROOT/"test.json"),weights=weight,
                            seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()/2**30))
        print(key,len(rows),round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    run()
