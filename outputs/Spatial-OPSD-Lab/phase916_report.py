"""Offline plan, training and answer checks. No dependencies outside the repository."""
import json
import math
import random
from statistics import mean
from phase916_design import (ROOT,ARMS,SEEDS,SPECS,read,sha,require,paths,prior,layouts,select_plans,spec,
                             verified,inner,digit)
from phase915_report import interval
from phase95_audit import prior as init_dir
from phase96_report import csv_text,publish


def manifests():
    require(read(ROOT/"protocol.json")==spec(),"Changed protocol")
    seen=prior()
    groups=paths()
    boards={}
    for name,group in groups.items():
        data=read(ROOT/(name+".json"))
        n=len(group)
        gs=set(data["glyphs"])
        views=2 if name=="train" else 3
        require(not seen.intersection(gs) and len(gs)==len(data["glyphs"])==(24+views)*n,"Glyphs")
        seen.update(gs)
        require(len({h for b in data["boards"] for h in b["images"]})==n*views,"Duplicate image")
        for b,design in zip(data["boards"],layouts(name,group),strict=True):
            fields=("id","moves") if name=="train" else tuple(design)
            require(b==dict({f:design[f] for f in fields},images=b["images"]) and
                    len(b["images"])==views,"Split or label leak")
        boards[name]=data["boards"]
    return boards,groups


def audit_plan(group):
    rows=[]
    digests=[]
    for start in range(0,len(group),8):
        key=f"planner-{start:03d}"
        digests.append(sha(ROOT/(key+".csv")))
        batch=verified(ROOT,key,"base")
        require([r["id"] for r in batch]==[f"plan-{i}" for i in range(start,start+8)],key)
        require(all(r["image"]=="" and 0<=int(r["tokens"])<=512 and
                    int(r["ended"])==int(int(r["tokens"])<512) for r in batch),key)
        rows.extend(batch)
    indices,pos=select_plans(rows,group)
    require(read(ROOT/"selection.json")==dict(selected=indices,positions=pos,planner=digests),"Selection")
    return indices,pos


def training(group):
    selected,pos=audit_plan(group)
    designs=list(layouts("train",group))
    teachers=read(ROOT/"teacher.json")
    require(len(teachers)==2*len(selected),"Teacher count")
    boards=read(ROOT/"train.json")["boards"]
    teacher_stats={}
    # The mapping was verified from historical generated single-digit tokens in Phase 9.9.
    from phase99_audit import TRAIN, ROOT as GATE, train_labels
    post=read(GATE/"posthoc.json")
    by_id=train_labels(read(TRAIN/"split.json")["train"],post)
    code={r["gold"]:by_id[r["id"]] for r in post["labels"]}
    for arm in ARMS:
        hits=[]
        for n,t in enumerate(teachers):
            i,v=selected[n//2],n%2
            require((t["id"],t["view"])==(i,v) and set(t)=={"id","view","teachers"},"Teacher row")
            b=designs[i]
            gold=b["new"] if v else b["digits"][b["target"]]
            outputs=t["teachers"]
            require(set(outputs)==set(ARMS) and all(0<=o["confidence"]<=1 for o in outputs.values()),"Teacher fields")
            require(outputs["T0"]["image"]==outputs["T1"]["image"]==boards[i]["images"][v],"Image")
            require((outputs["T2"]["image"]==outputs["T3"]["image"])==(pos[i]==b["target"]),"Location")
            hits.append(outputs[arm]["token"]==code[gold])
        teacher_stats[arm]=dict(single=sum(hits),both=sum(x and y for x,y in zip(hits[::2],hits[1::2])))
    n=len(selected)//2
    audit=[]
    for key in spec()["models"][1:]:
        arm,seed=key.split("-")
        f=ROOT/key
        meta=read(f/"train.json")
        inputs=dict(protocol=sha(ROOT/"protocol.json"),selection=sha(ROOT/"selection.json"),
                    teacher=sha(ROOT/"teacher.json"),initial=read(init_dir(seed)/"plan.json")["initial"])
        require(meta["inputs"]==inputs and meta["steps"]==sha(f/"steps.json") and
                meta["weights"]!=inputs["initial"] and 0<=meta["drift"]<=1e-6,key)
        if (f/"adapter.safetensors").exists():
            require(sha(f/"adapter.safetensors")==meta["adapter"],"Weights")
        order=list(range(n))
        random.Random(int(seed)).shuffle(order)
        log=read(f/"steps.json")
        for step,(r,j) in enumerate(zip(log,order,strict=True),1):
            require((r["step"],r["batch"])==(step,j) and len(r["kl"])==len(r["tokens"])==4 and
                    all(-1e-5<=v<math.inf for v in r["kl"]) and
                    math.isclose(mean(r["kl"]),r["loss"],rel_tol=1e-5,abs_tol=1e-6) and
                    0<r["norm"]<math.inf and "gold" not in r,key)
        audit.append(dict(model=key,steps=n,first10=mean(r["loss"] for r in log[:10]),
                          last10=mean(r["loss"] for r in log[-10:]),drift=meta["drift"],peak=meta["peak"]))
    return dict(candidates=len(group),valid=sum(j is not None for j in pos),selected=len(selected),
                location_hits=sum(pos[i]==designs[i]["target"] for i in selected),teachers=teacher_stats),audit


def score(key,boards):
    w="base" if key=="base" else read(ROOT/key/"train.json")["weights"]
    rows=verified(ROOT,key,w)
    data={r["id"]:r for r in rows}
    require(len(data)==len(rows)==3*len(boards),key)
    result=[]
    for b in boards:
        i=b["id"]
        guesses=[]
        for v,h in enumerate(b["images"]):
            r=data.pop(f"{i}-{v}")
            n=int(r["tokens"])
            require(r["image"]==h and 0<=n<=6 and int(r["ended"])==int(n<6),key)
            guesses.append(digit(r["raw"],n<6) or "")
        x,y,c=guesses
        j=b["target"]
        gold=b["digits"][j]
        both=(x,y)==(gold,b["new"])
        result.append(dict(model=key,id=i,length=len(b["moves"]),inner=int(inner(j)),target=j,
                gold=gold,new=b["new"],original=x,edited=y,control=c,both=int(both),
                robust=int(both and c==gold),single=((x==gold)+(y==b["new"]))/2,
                change=int(x!=y),unrelated_change=int(x!=c),valid=int(all(guesses))))
    return result


def analyze():
    panels,groups=manifests()
    train,audit=training(groups["train"])
    raw={key:score(key,panels["test"]) for key in spec()["models"]}
    def avg(rows):
        out={f:round(100*mean(r[f] for r in rows),3) for f in
             ("both","robust","single","change","unrelated_change","valid")}
        for ring in (0,1):
            out["inner" if ring else "outer"]=round(100*mean(r["both"] for r in rows if r["inner"]==ring),3)
        return out
    per_model={key:avg(rows) for key,rows in raw.items()}
    arms={arm:[v for k,v in raw.items() if k.split("-")[0]==arm] for arm in ["base"]+ARMS}
    rates={arm:avg(sum(values,[])) for arm,values in arms.items()}
    effects={}
    for a,b in [("T2","T1"),("T2","base"),("T3","T0"),("T0","T1"),("T3","T2")]:
        by_board=[]
        for i,row in enumerate(raw["base"]):
            by_board.append([dict(length=row["length"],inner=row["inner"],zero=0,
                        **{f:mean(t[i][f] for t in arms[a])-mean(t[i][f] for t in arms[b])
                           for f in ("both","robust","single")})])
        effects[a+"-"+b]={f:interval(by_board,f,"zero",91604) for f in ("both","robust","single")}
    return dict(train=train,models=per_model,rates=rates,effects=effects),audit,sum(raw.values(),[])


def main():
    s,audit,rows=analyze()
    t=s["train"]
    d,lo,hi=s["effects"]["T2-T1"]["both"]
    lines=["# Phase 9.16　裁图教师能否改善无工具学生？","",
           f"主比较为 T2 减 T1，160 组新路径的两图正确率差为 {d:+.2f} [{lo:+.2f}, {hi:+.2f}] 个百分点。",
           "",f"冻结基座规划 {t['candidates']} 条，解析有效 {t['valid']} 条。各层取相同数量，共 {t['selected']} 条，其中定位正确 {t['location_hits']} 条。学生只看整图与原指令。",
           "","表 1　各教师训练图对的首位置命中数，及学生在新图上的正确率与改答率（%）。三种子均值，基座一次。","",
           "|组别|教师两图都对|学生两图都对|内圈|外圈|三图都对|单图|换目标改答|换干扰格改答|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in s["rates"].items():
        label=dict(base="基座",T0="T0 真坐标整图",T1="T1 预测坐标整图",T2="T2 预测裁图",T3="T3 真坐标裁图")[k]
        lines.append("|"+label+"|"+str(t["teachers"].get(k,{}).get("both","—"))+"|"+
            "|".join(f"{r[f]:.2f}" for f in ("both","inner","outer","robust","single","change","unrelated_change"))+"|")
    lines+=["","表 2　按底图配对的差值及 95% 区间（百分点）。仅首行两图为主比较。","",
            "|比较|两图|三图|单图|","|---|---:|---:|---:|"]
    for key,metrics in s["effects"].items():
        lines.append("|"+key+"|"+"|".join(f"{v:+.2f} [{l:+.2f}, {h:+.2f}]" for v,l,h in metrics.values())+"|")
    lines+=["","两图要求原图和只换目标格的图都答对。三图额外要求只换对面格后仍正确。单图取前两张的均值。改答不等于答对。",
            "先在同图内平均种子，再按步数与内外圈分层重采样 5,000 次。零宽区间不能证明等效。区间不含重新训练的全部随机性。",
            "训练和留出均为 5×5，推理最多 6 token。这里评估同尺寸新路径上的首位置迁移，不能推断跨尺寸或多步生成的上限。","",
            "[逐图记录](per_group.csv) · [训练审计](training.csv) · [逐种子统计](summary.json) · [协议](protocol.json)",""]
    publish(ROOT,{"report.md":"\n".join(lines),"summary.json":json.dumps(s,indent=2)+"\n",
                  "training.csv":csv_text(audit),"per_group.csv":csv_text(rows)})


if __name__=="__main__":
    main()
