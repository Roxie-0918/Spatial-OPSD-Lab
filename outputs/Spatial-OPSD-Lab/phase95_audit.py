"""Standard-library audit of training and held-out Phase 9.5 artifacts."""
import math
import random
import re
from collections import Counter
from statistics import mean
from phase9_report import R,TRAIN,LAB,SEEDS,read,require,sha,csv_rows,audit_training

ROOT=R/"phase95-01"
ARMS=("base","A","B","C","D","E","F")
KEYS=["base"]+[a+"-"+s for a in ARMS[1:] for s in SEEDS]
LABELS={3:"3×3 角落",5:"5×5 内圈",7:"5×5 外角"}


def prior(seed):
    return TRAIN if seed=="913" else R/("phase9-route-"+seed)


def endpoint(n,moves):
    x=y=n//2
    for move in moves:
        require(move in ("up","down","left","right"),move)
        x+=(move=="right")-(move=="left")
        y+=(move=="down")-(move=="up")
        require(0<=x<n and 0<=y<n,"Out of bounds")
    return n*y+x


def stratum(r):
    return 7 if r["outer"] else r["size"]


def gate_summary(records,gates):
    require(len(records)==len(gates)==120,"Gate size")
    stats=[]
    for j,(r,g) in enumerate(zip(records,gates,strict=True)):
        require(j==r["pair"]==g["pair"] and 0<=g["target"]<=1.00001 and 0<=g["nuisance"]<=1.00001,j)
        require(math.isclose(g["raw"],.25+max(0,g["target"]-g["nuisance"])),"Gate score")
    for slot,n in [(3,60),(5,30),(7,30)]:
        block=[g for r,g in zip(records,gates) if stratum(r)==slot]
        avg=mean(g["raw"] for g in block)
        require(len(block)==n and all(math.isclose(g["scale"],g["raw"]/avg) for g in block),slot)
        stats.append(dict(group=LABELS[slot],pairs=n,mean_target=mean(x["target"] for x in block),
                          mean_nuisance=mean(x["nuisance"] for x in block),minimum=min(x["scale"] for x in block),
                          maximum=max(x["scale"] for x in block),mean_scale=mean(x["scale"] for x in block)))
    return stats


def splits():
    spec=read(ROOT/"protocol.json")
    crop=read(ROOT/"crop.json")
    require(crop["script"]==sha(LAB/"phase95_crop.py") and crop["protocol"]==sha(ROOT/"protocol.json")
            and crop["diagnostic"]==sha(ROOT/"diagnostic.json") and crop["test"]==sha(ROOT/"test.json"),"Crop teacher")
    extra=read(ROOT/"post.json")
    require(extra["script"]==sha(LAB/"phase95_post.py") and extra["protocol"]==sha(ROOT/"protocol.json") and
            extra["gate"]==sha(ROOT/"gate.json") and extra["test"]==sha(ROOT/"test.json"),"Post gate")
    require(spec["split"]==sha(ROOT/"train-split.json") and list(SEEDS)==spec["seeds"],"Training split")
    for f,h in spec["scripts"].items():
        require(sha(LAB/f)==h,f)
    orig=read(TRAIN/"split.json")
    train=read(ROOT/"train-split.json")
    test=read(ROOT/"test.json")
    require(test["script"]==sha(LAB/"phase95_eval.py") and test["protocol"]==sha(ROOT/"protocol.json"),"Test inputs")
    pools=list(orig["glyphs"].values())+[read(R/"phase92-01/split.json")["new_glyphs"],
          read(R/"phase93-01/split.json")["glyphs"],read(R/"phase94-01/manifest.json")["glyphs"],
          read(R/"phase94-01/confirm-plan.json")["glyphs"],train["new_glyphs"],test["glyphs"]]
    require(sum(map(len,pools))==len(set().union(*pools))==7200 and len(test["glyphs"])==1000,"Glyph isolation")
    for j,r in enumerate(train["rows"]):
        for arm in ("B","C"):
            pair=r[arm]
            moves=r["moves"]*(2 if arm=="C" and r["outer"] else 1)
            n=r["size"]
            y,x=divmod(endpoint(n,moves),n)
            require(pair[0]["image_sha256"]!=pair[1]["image_sha256"],"Duplicate")
            for row,old in zip(pair,orig["train"][2*j:2*j+2],strict=True):
                require(row["id"]==old["id"] and "gold" not in row and row["n"]==n and
                        re.findall(r"cell (up|down|left|right)\b",row["route"])==moves and
                        f"row {y+1}, column {x+1} " in row["locate"],row["id"])
                if n==3:
                    require(row["image_sha256"]==old["image_sha256"] and row["locate"]==old["locate"],"Core mismatch")
        require((r["B"]!=r["C"])==r["outer"] and
                r["B"][0]["image_sha256"]==r["C"][0]["image_sha256"],"Unpaired arms")
    records=test["records"]
    mapping={(r["pair"],r["task"],r["var"]):r for r in records}
    require(len(records)==len(mapping)==len({r["id"] for r in records})==480,"Test records")
    for i in range(40):
        initial=mapping[i,"short","initial"]
        g=initial["grid"]
        p=initial["pos"]
        f=initial["outer"]
        o=f+4 if f%5==0 else f-4
        require(len({g[x] for x in (p,24-p,f,24-f,o,24-o)})==6,"Ambiguous swaps")
        for var,j in (("inner",p),("outer",f),("other",o)):
            grid=list(g)
            grid[j],grid[24-j]=grid[24-j],grid[j]
            r=mapping[i,"short",var]
            require("".join(grid)==r["grid"] and r["prompt"]==initial["prompt"],"Invalid intervention")
        for var in ("initial","inner"):
            r=mapping[i,"short",var]
            core=mapping[i,"core","core-"+var]
            require(core["grid"]=="".join(r["grid"][z] for z in (6,7,8,11,12,13,16,17,18)) and
                    len(set(core["grid"]))==9 and core["prompt"]==r["prompt"],"Cores")
            for task in ("direct","detour"):
                rr=mapping[i,task,var]
                require(r["pos"]==rr["pos"] and r["image"]==rr["image"] and r["gold"]==rr["gold"],task)
        for var in ("initial","outer"):
            r=mapping[i,"far",var]
            require(r["pos"]==f and r["image"]==mapping[i,"short",var]["image"],"Outer reference")
    for r in records:
        n=3 if r["task"]=="core" else 5
        pos=endpoint(n,r["moves"])
        require(r["pos"]==pos and r["grid"][pos]==r["gold"],r["id"])
        if r["task"]=="direct":
            require(f"row {pos//n+1}, column {pos%n+1} " in r["prompt"],"Direct")
        else:
            require(re.findall(r"cell (up|down|left|right)\b",r["prompt"])==r["moves"],"Prompt")
    for var in ("inner","initial"):
        require(Counter(mapping[i,"short",var]["gold"] for i in range(40))==Counter({str(i):4 for i in range(10)}),"Balance")
    return train["rows"],records


def audit_model(arm,seed,train,gates):
    base=prior(seed)
    src=base if arm=="A" else ROOT/(arm+"-"+seed)
    cfg=read(src/"train.json")
    plan=read(base/"plan.json")
    require(all(plan[k]==(int(seed) if k=="seed" else v) for k,v in read(ROOT/"protocol.json")["plan"].items()),"Plan")
    if arm=="A":
        audit_training(src)
    else:
        require(cfg["arm"]==arm and cfg["seed"]==seed and cfg["initial"]==plan["initial"]!=cfg["weights"] and
                cfg["protocol"]==sha(ROOT/{"E":"post.json","F":"crop.json"}.get(arm,"protocol.json")) and
                cfg["gate"]==(sha(ROOT/"gate.json") if arm in ("D","E") else None),
                "Run protocol")
    steps=read(src/"steps.json")
    require(len(steps)==120 and sha(src/"steps.json")==cfg["steps"] and cfg["drift"]<=1e-6,"Bad steps")
    order=list(range(120))
    random.Random(int(seed)).shuffle(order)
    clipped=0
    saturated=0
    for j,(i,step) in enumerate(zip(order,steps,strict=True),1):
        pair=train[i]["B" if arm in ("A","B") else "C"]
        require(step["step"]==j and step.get("pair",i)==i and
                [x["id"] for x in step["rollouts"]]==[r["id"] for r in pair],"Order")
        require(sum(len(q["response_ids"]) for q in step["rollouts"])==step["tokens"] and
                step["tokens"]>=2 and math.isfinite(step["loss"]) and step["loss"]>=-1e-5,"Loss")
        scale=gates[i]["scale"] if arm in ("D","E") else 1.
        if arm=="F":
            require(step["cropped"]==(stratum(train[i])==5),"Incorrect crop")
        norm=step["grad_norm"]
        require(step.get("scale",1.)==scale and 0<norm<float("inf"),"Scale")
        clipped+=int(norm>1)
        # If both scaled and unscaled gradients exceed the threshold on the
        # same trajectory, norm clipping removes the scalar in exact arithmetic.
        saturated+=int(norm>=1 and norm/scale>=1)
    return dict(arm=arm,seed=seed,steps=120,answers=240,tokens=sum(x["tokens"] for x in steps),
                clipped=clipped,both_clipped=saturated if arm=="D" else None,drift=cfg["drift"],
                seconds=cfg.get("seconds",cfg.get("train_seconds")),weights=cfg["weights"],
                peak=cfg["peak"] if arm!="A" else read(src/"verified.json")["peak_gib"])


def read_scores(key,records,weight):
    path=ROOT/("scores-"+key+".csv")
    cfg=read(path.with_suffix(".json"))
    require(sha(path)==cfg["csv"] and cfg["test"]==sha(ROOT/"test.json") and
            cfg["weights"]==weight,"Unverified scores")
    data=csv_rows(path)
    predictions={r["id"]:r["raw"] for r in data}
    require(len(data)==len(predictions)==480 and predictions.keys()=={r["id"] for r in records},key)
    return predictions


def diagnostic(train,records,gates):
    meta=read(ROOT/"diagnostic.json")
    require(sha(ROOT/"diagnostic.csv")==meta["csv"] and meta["test"]==sha(ROOT/"test.json")
            and meta["train"]==sha(ROOT/"train-split.json") and meta["script"]==sha(LAB/"phase95_diagnose.py"),"Diagnostic")
    data=csv_rows(ROOT/"diagnostic.csv")
    lookup={(r["id"],r["view"]):r for r in data}
    require(len(lookup)==len(data)==420,"Diagnostic rows")
    parts={"train":[(r["pair"],z["id"],z["image_sha256"],None) for r in train if stratum(r)==5 for z in r["C"]],
           "test":[(r["pair"],r["id"],r["image"],r["gold"]) for r in records
                   if r["task"]=="short" and r["var"] in ("initial","inner")]}
    reference={r["id"]:r["raw"] for r in csv_rows(ROOT/"scores-base.csv")}
    result={}
    for split,items in parts.items():
        for view in ("coordinate","center","cell"):
            groups={}
            changed=0
            for i,uid,image,gold in items:
                r=lookup[uid,view]
                require(r["source"]==image and r["gold"]==lookup[uid,"coordinate"]["gold"]
                        and (gold is None or r["gold"]==gold),uid)
                if view=="coordinate" and split=="test":
                    changed+=r["raw"]!=reference[uid.replace("short","direct")]
                groups.setdefault(i,[]).append(r["raw"]==r["gold"])
            require(all(len(g)==2 for g in groups.values()),"Diagnostic pair")
            result[split+"_"+view]=dict(n=len(groups),single=sum(map(sum,groups.values())),
                                         pair=sum(map(all,groups.values())),changed=changed)
            if split=="train" and view=="coordinate":
                for ok,name in [(True,"good_weight"),(False,"bad_weight")]:
                    result[name]=mean(gates[i]["scale"] for i,v in groups.items() if all(v)==ok)
    return result
