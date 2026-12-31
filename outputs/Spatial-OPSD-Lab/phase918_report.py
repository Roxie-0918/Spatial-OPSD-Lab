"""Probe diagnostics, no GPU required."""
from phase916_report import manifests,training,layouts,ROOT as OLD,read,sha,require,mean,publish,csv_text
from phase915_report import DEV,boards_for,interval
from phase915_design import positions,verified,inner
from pathlib import Path
import json
import random
import math
from collections import defaultdict
ROOT=OLD.parent/"phase918-dev02"


def analyze():
    _,g=manifests()
    training(g["train"])
    p=read(ROOT/"protocol.json")
    audit=read(ROOT/"audit.json")
    require(p["code"]==sha(Path(__file__).with_name("phase918_run.py")) and p["parent"]==sha(OLD/"protocol.json")
            and p["dev"]==sha(DEV/"base.csv") and p["selected"]==sha(OLD/"selection.json") and audit["drift"]<=1e-6,"Source")
    train=list(layouts("train",g["train"]))
    dev=boards_for(DEV)
    plans=positions(verified(DEV,"base","base"),48)
    selection=read(OLD/"selection.json")
    selected=selection["selected"]
    signals=read(ROOT/"signals.json")
    require(selected==[i for t in signals for i in t["ids"]],"Order")
    from phase99_audit import TRAIN, ROOT as GATE, train_labels
    post=read(GATE/"posthoc.json")
    ids=train_labels(read(TRAIN/"split.json")["train"],post)
    code={r["gold"]:ids[r["id"]] for r in post["labels"]}
    tiny=[]
    per=[]
    rows=defaultdict(list)
    noise={}
    for mode,arm,seed in p["jobs"]:
        key=f"{mode}-{arm}-{seed}"
        f=ROOT/key
        r=read(f/"result.json")
        require(audit["results"][key]==sha(f/"result.json") and r["protocol"]==sha(ROOT/"protocol.json") and
                r["signals"]==sha(ROOT/"signals.json") and r["steps"]==sha(f/"steps.json") and
                r["initial"]==read(OLD/("T3-"+seed)/"train.json")["inputs"]["initial"],key)
        if (f/"adapter.safetensors").exists():
            require(sha(f/"adapter.safetensors")==r["adapter"],key)
        w=r["gates"]
        require(len(w)==120 and abs(sum(w)-120)<1e-6 and min(w)>0,key)
        for step in read(f/"steps.json"):
            j=step["batch"]
            require(math.isclose(mean(v*w[2*j+i//2] for i,v in enumerate(step["kl"])),step["loss"],rel_tol=1e-5),key)
        if arm=="repeat":
            for step,probe in r["probe"].items():
                hit=[]
                for i,(tok,teacher,loss) in enumerate(probe):
                    b=train[selected[i//2]]
                    hit.append(tok==code[b["new"] if i%2 else b["digits"][b["target"]]])
                tiny.append(dict(mode=mode,step=step,both=sum(x and y for x,y in zip(hit[::2],hit[1::2])),
                                 match=sum(x==y for x,y,_ in probe),kl=mean(v for _,_,v in probe)))
            continue
        wrong=[j for j,i in enumerate(selected) if (selection["positions"][i]+int(mode=="stress" and j%4==0))%25!=train[i]["target"]]
        noise[mode+"-"+arm]=dict(wrong=len(wrong),weight=mean(w[j] for j in wrong),ess=sum(w)**2/sum(v*v for v in w))
        guesses=iter(r["dev"])
        for i,b in enumerate(dev):
            a,y,c=[next(guesses) for _ in range(3)] if plans[i]!=None else [None]*3
            gold=code[b["digits"][b["target"]]]
            hit=int((a,y)==(gold,code[b["new"]]))
            t=dict(mode=mode,arm=arm,seed=seed,id=i,length=len(b["moves"]),inner=int(inner(b["target"])),
                   both=hit,robust=int(hit and c==gold))
            rows[mode,arm,i].append(t)
            per.append(t)
        require(next(guesses,None)==None,key)
    summary={}
    for k in noise:
        mode,arm=k.split("-")
        groups=[]
        for i in range(48):
            group=rows[mode,arm,i]
            base=rows[mode,"uniform",i]
            groups.append([dict(t,ref=u["both"]) for t,u in zip(group,base,strict=True)])
        flat=sum(groups,[])
        summary[k]=dict(**noise[k],both=sum(r["both"] for r in flat),robust=sum(r["robust"] for r in flat),
                         difference=interval(groups,"both","ref"))
    return dict(tiny=tiny,gates=summary),per


if __name__=="__main__":
    s,rows=analyze()
    lines=["# Phase 9.18　小样本拟合与错位门控","","表 1　重复学习同一批 16 对训练图，种子 913。route 输入移动指令，reader 输入真行列。","","|输入|更新数|两图正确 /16|教师匹配 /32|平均 KL|","|---|---:|---:|---:|---:|"]
    for r in s["tiny"]:
        lines.append(f"|{r['mode']}|{r['step']}|{r['both']}|{r['match']}|{r['kl']:.3f}|")
    lines+=["","表 2　固定基座规划并在整图上查询坐标。48 组开发图 × 3 种子。差值按底图配对，单位为百分点。","",
            "|条件与门控|错位数 /120|错位平均权重|有效对数|两图 /144|三图 /144|两图相对均匀 [95% 区间]|","|---|---:|---:|---:|---:|---:|---:|"]
    for k,r in s["gates"].items():
        d,l,h=r["difference"]
        lines.append(f"|{k}|{r['wrong']}|{r['weight']:.3f}|{r['ess']:.1f}|{r['both']}|{r['robust']}|{d:+.2f} [{l:+.2f}, {h:+.2f}]|")
    lines+=["","natural 用原始预测，stress 对每四对中的一对把教师裁图索引加一并对 25 取模，学生查询不变。confidence 取两张图教师最大概率的较小值，tv 取两次教师读数分布的总变差，joint 取乘积，random 打乱 tv。分数加 0.05 后全局归一化。","",
            "TV 利用了只更换目标格的配对构造。错位时裁图可能完全一样，这使检测易于实现，无法直接外推到普通照片。首位置诊断复用开发集，未校正多重比较。",""]
    publish(ROOT,{"report.md":"\n".join(lines),"summary.json":json.dumps(s,indent=2),"per_group.csv":csv_text(rows)})
