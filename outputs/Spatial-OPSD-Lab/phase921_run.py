"""Paired size transfer: append an outer ring to each 5x5 sample."""
import random
from pathlib import Path
import torch
from phase916_design import (ROOT as TRAIN,OLD,DEV,SEEDS,prior,paths,routes,layouts,locate,direct,endpoint,
                             sha,read,require)
from phase916_run import setup,prefix,tail,select,lock
from phase915_run import pool,render,image_sha
from phase917_probe import ROOT as READER
ROOT=TRAIN.parent/"phase921-size"


def prepare():
    ROOT.mkdir(exist_ok=True)
    excluded={tuple(b["moves"]) for d in (OLD,DEV) for b in read(d/"manifest.json")["boards"]}
    group=routes(92101,64,excluded.union(*paths().values()))
    old=prior().union(*(read(TRAIN/(k+".json"))["glyphs"] for k in ("train","test")))
    draw,glyphs=pool(92102,old)
    rng=random.Random(92103)
    boards=[]
    images={5:[],7:[]}
    for path in group:
        digits=rng.choices("0123456789",k=49)
        j=endpoint(7,path)
        new=rng.choice("0123456789".replace(digits[j],""))
        control=rng.choice("0123456789".replace(digits[48-j],""))
        tiles=[draw(int(d)) for d in digits]
        hashes={5:[],7:[]}
        for z,d in [(None,None),(j,new),(48-j,control)]:
            views=tiles.copy()
            if z!=None:
                views[z]=draw(int(d))
            core=[t for i,t in enumerate(views) if 1<=i//7<=5 and 1<=i%7<=5]
            for n,ts in [(5,core),(7,views)]:
                im=render(n,ts)
                images[n].append(im)
                hashes[n].append(image_sha(im))
        boards.append(dict(path=list(path),target=j,digits="".join(digits),new=new,control=control,
                           small=hashes[5],large=hashes[7]))
    require(len(set(glyphs))==64*51 and not old.intersection(glyphs),"Overlap")
    lock(ROOT/"manifest.json",dict(boards=boards,glyphs=glyphs))
    lock(ROOT/"protocol.json",dict(code=sha(Path(__file__)),manifest=sha(ROOT/"manifest.json"),
        source=sha(TRAIN/"protocol.json"),reader=sha(READER/"results.json"),
        primary="T2 vs base, 7x7 paired digit top1, all paths",
        control="base and reader with supplied endpoint; identical glyphs, only new perimeter",
        scoring="greedy unrestricted first generated token, three seed average within path"))
    return boards,images


@torch.no_grad()
def run():
    boards,images=prepare()
    m,p,a=setup()
    for n in (5,7):
        for mode in ("route","reader"):
            name=mode+str(n)
            if (ROOT/(name+".json")).exists():
                continue
            keys=["base"]+[(("T2" if mode=="route" else "reader")+"-"+s) for s in SEEDS]
            outputs={k:[] for k in keys}
            batch=2 if n==7 else 4
            for start in range(0,len(images[n]),batch):
                jobs=[]
                for i,im in enumerate(images[n][start:start+batch],start):
                    moves=boards[i//3]["path"]
                    z=endpoint(n,moves)
                    q=direct(moves) if mode=="route" else (f"What handwritten digit is in row {z//n+1}, column {z%n+1} of the grid? "
                       "Count rows from the top and columns from the left, starting at 1. Reply with the digit only.")
                    jobs.append((im,q))
                select(a,"base")
                x=prefix(m,p,jobs)
                for k in keys:
                    f=(TRAIN if mode=="route" else READER)/k
                    if k!="base":
                        require(sha(f/"adapter.safetensors")==read(f/"train.json")["adapter"],k)
                    select(a,k,f)
                    outputs[k]+=tail(m,x).argmax(-1).tolist()
            lock(ROOT/(name+".json"),outputs)
            print(name,"complete",flush=True)
    lock(ROOT/"hashes.json",{k+str(n):sha(ROOT/(k+str(n)+".json")) for k in ("reader","route") for n in (5,7)})


if __name__=="__main__":
    run()
