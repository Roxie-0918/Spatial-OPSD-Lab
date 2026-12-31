"""Phase 9.9: protocol and pure scoring rules shared by training and offline audits."""
import random
from statistics import mean
from phase98_design import ROOT as PREVIOUS, SEEDS, weights, R, require
from phase96_report import ROOT as PANELS, TRAIN, read, sha, LAB

ROOT=R/"phase99-01"
REUSED=("uniform","spatial")
NEW=("inverse","correction")
ARMS=REUSED+NEW
MODELS=["base"]+[a+"-"+s for s in SEEDS for a in ARMS]
VIEWS=("original","target","row")
SPEC=dict(arms=list(ARMS),seeds=list(SEEDS),reuse=list(REUSED),steps=60,batch=4,train_pairs=120,
          n=120,seed=9901,bootstrap_seed=9931,replicates=5000,views=list(VIEWS),limit=6,eval_batch=10,
          primary="correction - uniform, both paths correct on original, all 120 fresh boards",
          secondary="inverse - uniform; correction - inverse; inverse - spatial; target and same-row following; six correct",
          selection="final checkpoint only, no test-time teacher or probes",
          reliability="max teacher probability * TV(blank target) * (1 - mean TV(blank other corners))",
          need="(1 - student spatial score)/2; inverse ranks need, correction ranks need * reliability",
          weights="ascending midrank, 0.5 to 1.5; ties at average rank; no gradients",
          loss="first response position, full vocabulary reverse KL, same setup as 9.8")
FILES=("phase99_design.py","phase99_train.py","phase99_eval.py","phase98_cache.py","phase98_train.py",
       "phase98_design.py","phase97_probe.py","phase96_eval.py","phase9_infer.py","phase95_data.py",
       "phase94_grids.py","train_opsd_smoke.py")


def prior_glyphs():
    pools=list(read(TRAIN/"split.json")["glyphs"].values())+[read(R/"phase92-01/split.json")["new_glyphs"],
        read(R/"phase93-01/split.json")["glyphs"],read(R/"phase94-01/manifest.json")["glyphs"],
        read(R/"phase94-01/confirm-plan.json")["glyphs"],read(R/"phase95-01/train-split.json")["new_glyphs"],
        read(R/"phase95-01/test.json")["glyphs"]]+[read(PANELS/(k+".json"))["glyphs"] for k in ("confirm","dev","test")]
    used=set().union(*pools)
    require(len(used)==sum(map(len,pools))==9200,"Earlier panels changed")
    return used


def layouts():
    rng=random.Random(SPEC["seed"])
    n=SPEC["n"]
    for i in range(n):
        if i%10==0:
            digits=rng.sample(range(10),10)
            shifts=rng.sample(range(10),10)
        shift=shifts[i%10]
        order=digits[shift:]+digits[:shift]
        pos=(0,2,6,8)[i*4//n]
        yield dict(id=i,grid="".join(map(str,order[:9])),new=str(order[9]),
                   places=[pos,pos//3*3+2-pos%3,6-pos//3*3+pos%3,8-pos])


def reliable(row):
    def unit(v):
        require(-1e-5<=v<=1.00001,"Probability or TV out of range")
        return max(0.,min(1.,v))
    noise=mean(unit(row["tv_"+v]) for v in ("row","column","opposite"))
    return unit(row["confidence"])*unit(row["tv_target"])*(1-noise)


def assign(arm,scores,trust):
    require(arm in NEW and len(scores)==len(trust)==4,"4 answers required")
    require(all(-1.00001<=v<=1.00001 for v in scores) and all(0<=r<=1 for r in trust),"Gate input")
    need=[(1-max(-1.,min(1.,s)))/2 for s in scores]
    return weights(need if arm=="inverse" else [s*r for s,r in zip(need,trust)])


def folder(key):
    return (PREVIOUS if key.split("-")[0] in REUSED else ROOT)/key


def protocol():
    old=read(PREVIOUS/"protocol.json")
    require(old["train"]==sha(TRAIN/"split.json") and old["panels"]==sha(PANELS/"protocol.json"),"Input files")
    from phase9_report import verify_data_source
    verify_data_source(old["scripts"]["phase9_data.py"])
    require(all(sha(LAB/f)==h for f,h in old["scripts"].items() if f!="phase9_data.py"),"Old script")
    return dict(spec=SPEC,reference=sha(PREVIOUS/"protocol.json"),test=sha(ROOT/"test.json"),
                reused={k:sha(folder(k)/"train.json") for k in MODELS if k.split("-")[0] in REUSED},
                scripts={f:sha(LAB/f) for f in FILES})
