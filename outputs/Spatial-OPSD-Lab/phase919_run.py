"""Use existing local COCO data. No answer name in optimizer inputs."""
import io
import random
import re
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile
import torch
from PIL import Image
from safetensors.torch import save_file
from phase916_run import (setup,prefix,tail,lp,select,adapter_parameters,set_adapter_mode,fingerprint,
    reload_adapter,lock,reverse_kl,init_dir,generate,record,done)
from phase915_run import WORK,image_sha
from phase9_data import coco_meta
from phase919_design import ROOT,MODELS,SEEDS,protocol,sha,require,read

CROP="What is the main object shown? Reply with its common English category name only."


def prepare():
    ROOT.mkdir(exist_ok=True)
    for file,h in coco_meta()["files"].items():
        require(sha(WORK/file)==h,file)
    names={int(i):name for i,name in re.findall(r"^  (\d+): (.+)$",(WORK/"coco-names.yaml").read_text(encoding="utf8"),re.M)}
    ds=[]
    with ZipFile(WORK/"coco128-kaggle.zip") as z:
        for path in sorted(k for k in z.namelist() if k.endswith(".jpg")):
            label=path.replace("/images/","/labels/").replace(".jpg",".txt")
            if label not in z.namelist():
                continue
            boxes=[]
            for line in z.read(label).decode().splitlines():
                cat,*xy=line.split()
                x,y,w,h=map(float,xy)
                if w*h>=.01:
                    boxes.append((w*h,int(cat),[max(0,min(1000,round(t*1000))) for t in (x-w/2,y-h/2,x+w/2,y+h/2)]))
            boxes.sort(reverse=True)
            if len({x[1] for x in boxes})<2:
                continue
            pair=[boxes[0],next(t for t in boxes if t[1]!=boxes[0][1])]
            im=Image.open(io.BytesIO(z.read(path))).convert("RGB")
            im.thumbnail((448,448),Image.Resampling.LANCZOS)
            data=[]
            for _,cat,box in pair:
                crop=im.crop(tuple(round(t*s/1000) for t,s in zip(box,im.size*2)))
                crop=crop.resize((224,224),Image.Resampling.BICUBIC)
                query=(f"What object is enclosed by the bounding box {box}? Coordinates are [left, top, right, bottom], "
                       "using 0 to 1000 from top left to bottom right. Reply with its common English category name only.")
                data.append((query,crop,names[cat],box))
            ds.append((Path(path).stem,im,data))
    random.Random(91901).shuffle(ds)
    require(len(ds)==74 and len({image_sha(im) for _,im,_ in ds})==74,"COCO split")
    manifest=[]
    train=[]
    jobs=[]
    for i,(name,im,pair) in enumerate(ds):
        row=dict(id=name,split="train" if i<44 else "dev",image=image_sha(im),boxes=[t[3] for t in pair],
                 crops=[image_sha(t[1]) for t in pair])
        if i<44:
            train.append([(im,q,c) for q,c,_,_ in pair])
        else:
            row["labels"]=[t[2] for t in pair]
            for j,(q,c,_,_) in enumerate(pair):
                jobs.append((f"{name}-{j}",im,q,c))
        manifest.append(row)
    lock(ROOT/"manifest.json",manifest)
    lock(ROOT/"protocol.json",protocol())
    return train,jobs


def run():
    train,jobs=prepare()
    m,p,a=setup()
    params=adapter_parameters(a)
    for t in params.values():
        t.requires_grad_(True)
    require({id(t) for t in params.values()}=={id(t) for t in m.parameters() if t.requires_grad},"LoRA")
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="cache-") as tmp:
        def load(j):
            return torch.load(Path(tmp)/f"{j}.pt",map_location=m.device,weights_only=True)
        set_adapter_mode(a,False)
        for j in range(22):
            rows=sum(train[2*j:2*j+2],[])
            full=[(im,q) for im,q,c in rows]
            crop=[(c,CROP) for im,q,c in rows]
            if j==0:
                anchor=full,crop
            with torch.no_grad():
                torch.save((prefix(m,p,full),lp(m,p,crop)),Path(tmp)/f"{j}.pt")
        set_adapter_mode(a,True)
        for key in MODELS[1:]:
            arm,seed=key.split("-")
            f=ROOT/key
            f.mkdir(exist_ok=True)
            if (f/"train.json").exists():
                require(read(f/"train.json")["adapter"]==sha(f/"adapter.safetensors"),key)
                continue
            torch.manual_seed(int(seed))
            with torch.no_grad():
                for layer in a.values():
                    torch.nn.init.kaiming_uniform_(layer.lora_A,a=5**.5)
                    layer.lora_B.zero_()
            start=fingerprint(params)
            require(start==read(init_dir(seed)/"plan.json")["initial"],key)
            opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.)
            rng=random.Random(int(seed))
            steps=[]
            for epoch in range(2):
                order=list(range(22))
                rng.shuffle(order)
                for j in order:
                    x,t=load(j)
                    if arm=="swapped":
                        t=t[[1,0,3,2]]
                    opt.zero_grad(set_to_none=True)
                    kl=reverse_kl(tail(m,x),t)
                    require(not t.requires_grad and torch.isfinite(kl).all() and kl.min()>=-1e-5,key)
                    kl.mean().backward()
                    norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True).item()
                    require(norm>0,key)
                    opt.step()
                    steps.append(dict(batch=j,kl=kl.tolist(),norm=norm))
            with torch.no_grad():
                x,t=load(0)
                require(torch.equal(lp(m,p,anchor[0]),tail(m,x)),"Replay")
                set_adapter_mode(a,False)
                drift=(lp(m,p,anchor[1])-t).abs().max().item()
                require(drift<=1e-6,key)
                set_adapter_mode(a,True)
                state={k:v.detach().cpu().contiguous() for k,v in params.items()}
                require(fingerprint(params)!=start and all(torch.isfinite(t).all() for t in state.values()),key)
                file=f/"adapter.safetensors"
                if not file.exists():
                    save_file(state,file)
                for t in params.values():
                    t.zero_()
                reload_adapter(a,file)
                require(all(torch.equal(state[k],v.cpu()) for k,v in params.items()),key)
            lock(f/"steps.json",steps)
            lock(f/"train.json",dict(initial=start,protocol=sha(ROOT/"protocol.json"),adapter=sha(file),
                 weights=fingerprint(params),drift=drift,steps=sha(f/"steps.json")))
            print("fit",key,flush=True)
    with torch.inference_mode():
        for key in MODELS:
            w=select(a,key,ROOT/key)
            if done(ROOT,key,w):
                continue
            start=time.monotonic()
            rows=generate(m,p,[(name,im,q) for name,im,q,c in jobs],10)
            if key=="base":
                rows+=generate(m,p,[("crop-"+name,c,CROP) for name,im,q,c in jobs],10)
            record(ROOT,key,w,rows,start)


if __name__=="__main__":
    run()
