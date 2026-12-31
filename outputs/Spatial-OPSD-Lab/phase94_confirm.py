"""Independent, balanced 5x5 intervention after the exploratory cohort."""
from pathlib import Path
import time
import random
import hashlib
import gzip
import torch
from transformers import GenerationConfig
from PIL import Image,ImageOps
from phase94_grids import seen,WORK,MNIST,endpoint,question,render,image_sha
from phase94_infer import (ROOT,R,TRAIN,SOURCE,SEEDS,prior,read,sha,require,save_json,load_base,attach_adapters,
                           reload_adapter,adapter_parameters,fingerprint,set_adapter_mode,predict)
from phase9_report import csv_text


def prepare():
    used=seen().union(read(ROOT/"manifest.json")["glyphs"])
    require(len(used)==4240,"Unexpected split")
    raw,ys=[gzip.decompress((WORK/f).read_bytes()) for f in MNIST]
    for f,h in MNIST.items():
        require(sha(WORK/f)==h,f)
    pools=[[] for _ in range(10)]
    for j,d in enumerate(ys[8:]):
        pix=raw[16+j*784:16+(j+1)*784]
        key=hashlib.sha256(pix).hexdigest()
        if key not in used:
            used.add(key)
            pools[d].append((key,pix))
    rng=random.Random(9497)
    for pool in pools:
        rng.shuffle(pool)
    orders=[]
    for _ in range(4):
        seq=rng.sample(range(10),10)
        orders.extend(seq[i:]+seq[:i] for i in range(10))
    rng.shuffle(orders)
    glyphs=[]
    jobs=[]
    records=[]
    for i,order in enumerate(orders):
        moves=["left" if i%2==0 else "right","up" if i%4<2 else "down"]
        if i%8<4:
            moves.reverse()
        target=endpoint(5,moves)
        far=endpoint(5,moves*2)
        other=far+4 if far%5==0 else far-4
        pairs={"outer":(far,24-far),"other":(other,24-other),"inner":(target,24-target)}
        digits=[rng.randrange(10) for _ in range(25)]
        # Six intervened cells are mutually distinct. Each takes each digit four times.
        for j,d in zip(sum(pairs.values(),()),order[:6],strict=True):
            digits[j]=d
        tiles=[]
        for d in digits:
            key,pix=pools[d].pop()
            glyphs.append(key)
            tiles.append(ImageOps.invert(Image.frombytes("L",(28,28),pix)).resize((84,84),Image.Resampling.BICUBIC).convert("RGB"))
        q=question(5,moves,False)
        for var,(x,y) in [("initial",(0,0)),*pairs.items()]:
            cells=list(range(25))
            cells[x],cells[y]=cells[y],cells[x]
            img=render(5,[tiles[k] for k in cells])
            uid=f"{i:02d}-{var}"
            jobs.append((uid,img,q))
            records.append(dict(id=uid,pair=i,var=var,moves=moves,grid="".join(str(digits[j]) for j in cells),
                                image=image_sha(img),inner=target,outer=far,other=other,prompt=q))
    path=ROOT/"confirm-plan.json"
    spec=dict(script=sha(Path(__file__)),seed=9497,glyphs=glyphs,records=records,batch=8,limit=6,
              primary="fraction tracking both same-direction outer digits, dual minus base",
              controls="swap unrelated diagonal and true inner target separately",
              selection="all 40 groups, three training seeds; all final weights")
    if not path.exists():
        save_json(path,spec)
    require(spec==read(path) and len(glyphs)==len(set(glyphs))==1000,"Confirm drift")
    return jobs


@torch.inference_mode()
def run():
    jobs=prepare()
    dest=ROOT/"confirm.csv"
    require(not dest.exists(),"Already evaluated")
    t=time.monotonic()
    model,proc=load_base(Path(read(SOURCE/"step512/config.json")["model"]))
    proc.tokenizer.padding_side="left"
    adapters=attach_adapters(model,**read(TRAIN/"plan.json")["lora"])
    model.requires_grad_(False)
    model.eval()
    cfg=GenerationConfig(do_sample=False,max_new_tokens=6,eos_token_id=model.generation_config.eos_token_id,
                         pad_token_id=model.generation_config.pad_token_id)
    results=[]
    for arm in ("base","original","mixed","dual"):
        for seed in (SEEDS if arm!="base" else ["-"]):
            weight="base"
            if arm!="base":
                d={"original":prior(seed),"mixed":R/"phase92-01"/seed,"dual":R/"phase93-01"/seed}[arm]
                reload_adapter(adapters,d/"adapter.safetensors")
                weight=fingerprint(adapter_parameters(adapters))
                require(weight==read(d/"train.json")["weights"],arm)
            set_adapter_mode(adapters,arm!="base")
            for i in range(0,len(jobs),8):
                part=jobs[i:i+8]
                pred=predict(model,proc,cfg,[(im,q) for uid,im,q in part])
                for (uid,_,_),ans in zip(part,pred,strict=True):
                    results.append(dict(arm=arm,seed=seed,id=uid,raw=ans,weights=weight))
            print(arm,seed,round(time.monotonic()-t,1),flush=True)
    dest.write_bytes(csv_text(results).encode("utf-8"))
    save_json(ROOT/"confirm.json",dict(plan=sha(ROOT/"confirm-plan.json"),csv=sha(dest),
              peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-t))


if __name__=="__main__":
    run()
