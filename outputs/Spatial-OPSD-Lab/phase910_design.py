"""Locked Phase 9.10 transfer protocol. No model selection or training."""
from phase99_design import (prior_glyphs,ROOT as PREV,MODELS,ARMS,SEEDS,R,LAB,
                           folder,read,sha,require)
from phase96_report import ROOT as P96
from phase95_audit import endpoint
import random

ROOT=R/"phase910-01"
SEED=91001
N=40
SIZES={"small":(240,20,6),"large":(440,10,6),"nyu":(128,12,8),"coco":(106,12,8),"count":(491,12,8)}
SPEC=dict(models=MODELS,seed=SEED,n=N,sizes={k:list(v) for k,v in SIZES.items()},
          primary="correction - uniform: 5x5 two-step inner, both target-swap images correct",
          secondary="3/4 moves; inner vs outer; COCO mirrors; NYU name under both orders; CountBenchQA",
          checkpoints="frozen final only",bootstrap=5000,bootstrap_seed=91002)
CODES=["phase910_design.py","phase910_data.py","phase910_run.py","phase96_eval.py","phase9_infer.py",
       "phase94_grids.py","phase95_data.py","phase99_design.py","train_opsd_smoke.py"]


def old():
    return prior_glyphs().union(read(PREV/"test.json")["glyphs"])


def designs():
    rng=random.Random(SEED)
    # Ten-way balancing in all four manipulated positions.
    orders=[]
    for _ in range(4):
        d=rng.sample(range(10),10)
        orders.extend(d[j:]+d[:j] for j in range(10))
    rng.shuffle(orders)
    filler=[digit for digit,n in enumerate([63,80,63,63,63,4,63,63,35,63]) for _ in range(n)]
    rng.shuffle(filler)
    fives=0
    opposite=dict(up="down",down="up",left="right",right="left")
    center=[6,7,8,11,12,13,16,17,18]
    for i,d in enumerate(orders):
        u="up" if i%4<2 else "down"
        v="left" if i%2==0 else "right"
        if i%8>=4:
            u,v=v,u
        routes=dict(short=[u,v],side=[u,v,opposite[u]],detour=[opposite[u],v,u,u],outer=[u,v,u,v])
        target,side,far=[endpoint(5,routes[x]) for x in ("short","side","outer")]
        require(target==endpoint(5,routes["detour"]),"Endpoint mismatch")
        digits=[None]*25
        for pos,digit in zip((target,side,far,24-far),d[:4],strict=True):
            digits[pos]=digit
        # Avoid exhausting the remaining digit-5 pool (42 glyphs before this study).
        rest=rng.sample([k for k in range(10) if k not in d[:2] and (k!=5 or fives<22)],7)
        fives+=int(5 in rest)
        for k in center:
            if digits[k] is None:
                digits[k]=rest.pop()
        for k in range(25):
            if digits[k] is None:
                digits[k]=filler.pop()
        yield dict(pair=i,digits="".join(map(str,digits)),routes=routes,target=target,side=side,far=far)


def plan():
    weights={}
    refs={}
    for k in MODELS:
        if k=="base":
            weights[k]=k
            continue
        f=folder(k)
        meta=read(f/"train.json")
        require(meta["steps"]==sha(f/"steps.json") and meta["protocol"]==sha(f.parent/"protocol.json"),k)
        weights[k]=meta["weights"]
        refs[k]=sha(f/"train.json")
    return dict(spec=SPEC,weights=weights,refs=refs,previous=sha(PREV/"protocol.json"),
                manifest=sha(ROOT/"manifest.json"),code={f:sha(LAB/f) for f in CODES})
