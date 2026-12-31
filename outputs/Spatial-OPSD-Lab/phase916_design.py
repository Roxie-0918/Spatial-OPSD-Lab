"""Frozen design of the single-position teacher transfer test."""
import random
from collections import defaultdict
from phase915_design import (R, LAB, DEV, OLD, read, sha, require, SEEDS, verified, used, inner,
                             routes, endpoint, positions, direct, question, locate, OCR, digit)

ROOT = R/"phase916-01"
ARMS = ["T0", "T1", "T2", "T3"]
MODELS = ["base"]+[arm+"-"+seed for seed in SEEDS for arm in ARMS]
SPECS = {"train":(91601,160), "test":(91602,160)}
FILES = ["phase916_design.py","phase916_run.py","phase916_report.py","phase915_design.py","phase915_report.py",
         "phase915_run.py","phase914_run.py","phase914_design.py","phase913_replay.py",
         "phase913_design.py","phase912_run.py","phase912_design.py","phase96_eval.py",
         "phase95_data.py","phase94_grids.py","phase97_probe.py","phase98_cache.py",
         "phase9_route.py","train_opsd_smoke.py","train_nyu_opsd.py","phase95_audit.py",
         "phase65_train.py","phase99_audit.py","phase96_report.py"]


def paths():
    exclude={tuple(b["moves"]) for d in (OLD,DEV) for b in read(d/"manifest.json")["boards"]}
    panels={}
    for name,(seed,n) in SPECS.items():
        group=routes(seed,n,exclude)
        require(not set(group).intersection(exclude),"Path overlap")
        exclude.update(group)
        panels[name]=group
    return panels


def prior():
    keys = used().union(read(DEV/"manifest.json")["glyphs"])
    require(len(keys)==15608,"Glyph exclusion")
    return keys


def layouts(name, group):
    rng=random.Random(SPECS[name][0]+10)
    for i,path in enumerate(group):
        values="".join(rng.choices("0123456789",k=25))
        j=endpoint(5,path)
        new=rng.choice("0123456789".replace(values[j],""))
        control=rng.choice("0123456789".replace(values[24-j],""))
        yield dict(id=i,moves=list(path),target=j,digits=values,new=new,control=control)


def select_plans(plans, group):
    """No labels, location correctness or teacher scores affect inclusion."""
    pos=positions(plans,len(group))
    bins=defaultdict(list)
    for i,(pred,path) in enumerate(zip(pos,group,strict=True)):
        if pred is not None:
            bins[len(path),inner(endpoint(5,path))].append(i)
    require(len(bins)==4,"Missing stratum")
    n=min(30,min(map(len,bins.values())))
    indices=[i for key in sorted(bins) for i in bins[key][:n]]
    random.Random(91603).shuffle(indices)
    return indices,pos


def spec():
    return dict(arms=dict(T0="whole at program endpoint", T1="whole at frozen text prediction",
                          T2="crop at same frozen prediction", T3="crop at program endpoint"),
                models=MODELS, teacher="base disabled LoRA; no fallback; valid predicted paths only for all arms",
                train="first <=30 valid per length x ring, minimum across strata, original + target edit per route",
                student="original image and movement only; uniform full-vocabulary reverse KL at first answer position",
                batch=4, epochs=1, lr=1e-4, clip=1., weight_decay=0., optimizer="AdamW", layers=8, rank=8, alpha=16,
                primary="T2 - T1 both images correct on all 160 unseen 5x5 routes; also report T2-base",
                diagnostics="T3-T0; T0-T1; T3-T2; inner and outer; all three views; raw digit changes",
                evaluation="greedy 6 tokens, 9.14 final digit + EOS, original, target edit, opposite edit",
                seed=91604, bootstrap=5000, strata="length x ring; seed average within route",
                planner_tokens=512, generation_batch=8, glyphs=sha(DEV/"manifest.json"),
                split={name:sha(ROOT/(name+".json")) for name in SPECS},
                code={f:sha(LAB/f) for f in FILES})
