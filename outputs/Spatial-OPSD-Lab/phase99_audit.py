"""Standard-library replay of the training schedule, gate weights and post-training checks."""
import math
import random
import re
from statistics import mean
from phase99_design import (ROOT,NEW,SEEDS,TRAIN,SPEC,MODELS,PREVIOUS,LAB,read,sha,require,folder,
                            prior_glyphs,layouts,protocol,reliable,assign)
from phase96_report import panels,prior
from phase98_report import audit as old_audit


def check_panel():
    panels()
    require(read(ROOT/"protocol.json")==protocol(),"Protocol or training source changed")
    panel=read(ROOT/"test.json")
    keys=panel["glyphs"]
    require(len(set(keys))==len(keys)==SPEC["n"]*10 and not prior_glyphs().intersection(keys),"Glyph overlap")
    images=[]
    for r,layout in zip(panel["records"],layouts(),strict=True):
        require(layout=={k:v for k,v in r.items() if k!="images"} and len(r["images"])==3,"Layout")
        images.extend(r["images"])
    require(len(set(images))==3*SPEC["n"],"Repeated test board")
    return panel["records"]


def train_labels(src,post):
    # Replay the initial RNG draws of grid_items. Only the ten pool sizes are needed.
    counts=post["counts"]
    require(len(counts)==10 and sum(counts)==60000,"MNIST split")
    rng=random.Random(914)
    # grid_items iterates defaultdict.values() by first occurrence in the
    # checksum-verified MNIST training labels, not numeric label order.
    for digit in (5,0,4,1,9,2,3,6,7,8):
        rng.shuffle(list(range(counts[digit])))
    goals=[]
    for _ in range(12):
        perm=rng.sample(range(10),10)
        goals.extend(zip(perm,perm[1:]+perm[:1]))
    rng.shuffle(goals)
    expected=[str(v) for pair in goals for v in pair]
    require(post["labels"]==[dict(id=r["id"],gold=g) for r,g in zip(src,expected,strict=True)],"Label reconstruction")
    # Recover the actual tokenizer mapping from historical generation records.
    tokens={}
    for seed in SEEDS:
        for x in read(prior(seed)/"steps.json"):
            for r in x["rollouts"]:
                if r["text"] in "0123456789" and len(r["text"])==len(r["response_ids"])==1:
                    code=r["response_ids"][0]
                    require(tokens.setdefault(r["text"],code)==code,"Ambiguous digit")
    require(len(tokens)==len(set(tokens.values()))==10,"Missing digit tokens")
    return {r["id"]:tokens[g] for r,g in zip(src,expected,strict=True)}


def verify_teachers(rows,src):
    for r,s in zip(rows,src,strict=True):
        require(r["id"]==s["id"] and 0<=r["token"]<151936 and "gold" not in r,"Teacher identity")
        require(math.isclose(r["trust"],reliable(r),abs_tol=1e-8),"Teacher trust")
    return {r["id"]:r for r in rows}


def audit_new(key,src,teachers):
    arm,seed=key.split("-")
    d=folder(key)
    meta=read(d/"train.json")
    require(meta["key"]==key and meta["initial"]==read(prior(seed)/"plan.json")["initial"]!=meta["weights"],key)
    require(meta["protocol"]==sha(ROOT/"protocol.json") and meta["teacher"]==sha(ROOT/"teacher.json")
            and meta["steps"]==sha(d/"steps.json") and 0<=meta["drift"]<=1e-6 and meta["peak"]>0,key)
    file=d/"adapter.safetensors"
    if file.exists():
        require(sha(file)==meta["adapter"],"Adapter hash")
    log=read(d/"steps.json")
    order=list(range(SPEC["steps"]))
    random.Random(int(seed)).shuffle(order)
    angles=[]
    for k,(step,i) in enumerate(zip(log,order,strict=True),1):
        rows=step["rows"]
        require(step["step"]==k and step["batch"]==i and 0<step["norm"]<math.inf,"Update")
        require([r["id"] for r in rows]==[s["id"] for s in src[4*i:4*i+4]],"Schedule")
        for r in rows:
            require("gold" not in r and 0<=r["token"]<151936 and -1e-5<=r["kl"]<math.inf,"Rollout")
            tv=[r["tv_"+v] for v in ("target","row","column","opposite")]
            require(all(0<=v<=1.00001 for v in tv) and abs(r["spatial"]-tv[0]+mean(tv[1:]))<1e-5,"Signal")
        w=assign(arm,[x["spatial"] for x in rows],[teachers[x["id"]]["trust"] for x in rows])
        require(w==[x["weight"] for x in rows] and abs(sum(w)-4)<1e-8,"Incorrect gate")
        require(math.isclose(mean(x["weight"]*x["kl"] for x in rows),step["loss"],rel_tol=1e-5,abs_tol=1e-6),"Loss")
        c=step["direction"]
        if k==1 or k%10==0:
            require(-1<=c["post"]<=1 and abs(c["pre"]-c["post"])<1e-4,"Gradient")
            angles.append(math.degrees(math.acos(c["post"])))
        else:
            require(c is None,"Inspection schedule")
    return dict(model=key,weights=meta["weights"],steps=len(log),answers=len(log)*4,
         nonuniform=sum(any(v["weight"]!=1 for v in step["rows"]) for step in log),
         clipped=sum(x["norm"]>1 for x in log),angle=mean(angles),checks=len(angles),changed=sum(t>1 for t in angles),
         drift=meta["drift"],seconds=meta["seconds"],peak=meta["peak"])


def diagnosis(key,src,teachers,gold):
    routes={r["id"]:re.findall(r"cell (up|down|left|right)\b",r["route"]) for r in src}
    log=read(folder(key)/"steps.json")
    rows=[x for step in log for x in step["rows"]]
    def avg(sub,field="weight"):
        return mean(r[field] for r in sub) if sub else None
    def teacher_hit(r):
        return teachers[r["id"]]["token"]==gold[r["id"]]
    def student_hit(r):
        return r["token"]==gold[r["id"]]
    fixes=[r for r in rows if teacher_hit(r) and not student_hit(r)]
    solved=[r for r in rows if teacher_hit(r) and student_hit(r)]
    bad=[r for r in rows if not teacher_hit(r)]
    hard=[r for r in rows if routes[r["id"]] in (["right","up"],["left","down"])]
    require(len(hard)==60 and len(fixes)+len(solved)+len(bad)==240,"Coverage")
    # Freeze the student state at each step and vary only the use of the teacher.
    differs=0
    for step in log:
        current=step["rows"]
        s=[x["spatial"] for x in current]
        trust=[teachers[x["id"]]["trust"] for x in current]
        differs+=int(assign("inverse",s,trust)!=assign("correction",s,trust))
    return dict(model=key,fixable=len(fixes),fix_weight=avg(fixes),solved_weight=avg(solved),
                teacher_error_weight=avg(bad),difficult_weight=avg(hard),rank_changes=differs,
                high_kl=avg([r for r in rows if r["weight"]>1],"kl"),low_kl=avg([r for r in rows if r["weight"]<1],"kl"))


def training():
    post=read(ROOT/"posthoc.json")
    require(post["script"]==sha(LAB/"phase99_post.py") and post["teacher"]==sha(ROOT/"teacher.json") and
            post["fits"]=={k:sha(folder(k)/"train.json") for k in MODELS[1:]},"Post-training check")
    src=read(TRAIN/"split.json")["train"]
    require(len(src)==len({r["id"] for r in src})==240 and all("gold" not in r for r in src),"Source")
    teachers=verify_teachers(read(ROOT/"teacher.json"),src)
    gold=train_labels(src,post)
    stats={}
    exposure=[]
    first={}
    for k in MODELS[1:]:
        arm,seed=k.split("-")
        stats[k]=audit_new(k,src,teachers) if arm in NEW else old_audit(k,src)
        before=[{f:v for f,v in x.items() if f!="weight"} for x in read(folder(k)/"steps.json")[0]["rows"]]
        require(first.setdefault(seed,before)==before,"Different first-batch predictions")
        exposure.append(diagnosis(k,src,teachers,gold))
    require(len({v["weights"] for v in stats.values()})==12,"Duplicate trained weights")
    good=[r["trust"] for uid,r in teachers.items() if r["token"]==gold[uid]]
    bad=[r["trust"] for uid,r in teachers.items() if r["token"]!=gold[uid]]
    return stats,exposure,dict(correct=len(good),wrong=len(bad),correct_trust=mean(good) if good else None,
                               wrong_trust=mean(bad) if bad else None)
