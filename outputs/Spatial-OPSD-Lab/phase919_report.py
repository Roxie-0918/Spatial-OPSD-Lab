"""Paired open-ended image object naming audit."""
import json
import random
from statistics import mean
from phase919_design import ROOT,MODELS,SEEDS,protocol,sha,require,read
from phase9_report import ALIAS
from phase96_report import verified,publish,csv_text
from phase910_report import paired


def analyze():
    require(read(ROOT/"protocol.json")==protocol(),"Protocol")
    manifest=read(ROOT/"manifest.json")
    require(len(set(t["image"] for t in manifest))==len(manifest)==74 and
            all("labels" not in t for t in manifest[:44]),"Split")
    scores={}
    for k in MODELS:
        w="base"
        if k!="base":
            f=ROOT/k
            meta=read(f/"train.json")
            w=meta["weights"]
            require(meta["protocol"]==sha(ROOT/"protocol.json") and meta["steps"]==sha(f/"steps.json")
                    and meta["drift"]<=1e-6 and w!=meta["initial"],k)
            if (f/"adapter.safetensors").exists():
                require(sha(f/"adapter.safetensors")==meta["adapter"],k)
            rng=random.Random(int(k.split("-")[1]))
            order=[]
            for _ in range(2):
                idx=list(range(22))
                rng.shuffle(idx)
                order.extend(idx)
            require(order==[s["batch"] for s in read(f/"steps.json")],k)
        raw=verified(ROOT,k,w)
        records={r["id"]:r for r in raw}
        require(len(records)==len(raw),k)
        for model in ([k,"crop"] if k=="base" else [k]):
            scores[model]=[]
            for b in manifest[44:]:
                ans=[]
                for j in (0,1):
                    crop=model=="crop"
                    r=records.pop(("crop-" if crop else "")+b["id"]+"-"+str(j))
                    require(r["image"]==(b["crops"][j] if crop else b["image"]) and
                            0<=int(r["tokens"])<=10 and int(r["ended"])==int(int(r["tokens"])<10),k)
                    s=r["raw"].strip().lower().rstrip(".") if int(r["ended"]) else ""
                    ans.append(ALIAS.get(s,s))
                a,c=b["labels"]
                scores[model].append(dict(model=model,id=b["id"],gold0=a,gold1=c,r0=ans[0],r1=ans[1],
                    both=int(ans==[a,c]),single=mean([a==ans[0],c==ans[1]]),changed=int(ans[0]!=ans[1])))
        require(not records,k)
    groups={k:[rr for model,rr in scores.items() if model.split("-")[0]==k] for k in ("base","crop","matched","swapped")}
    rates={k:{f:100*mean(t[f] for r in vv for t in r) for f in ("both","single","changed")} for k,vv in groups.items()}
    effects={}
    for a,b in [("matched","base"),("matched","swapped"),("crop","base")]:
        effects[a+"-"+b]={f:paired([[mean(r[i][f] for r in groups[a])-mean(r[i][f] for r in groups[b])]
                           for i in range(30)],91902) for f in ("both","single")}
    return dict(rates=rates,effects=effects),sum(scores.values(),[])


if __name__=="__main__":
    s,rows=analyze()
    lines=["# Phase 9.19　COCO128 区域命名探索","","按原图分训练 44 张、评测 30 张。每张选择面积至少 1% 的最大框及另一类别最大框。学生看整图及归一化坐标，教师用标注框裁图或同图交叉错配裁图。两轮首位置蒸馏，三种子。","",
           "表 1　每张图询问两个不同类别的框。单位 %，采用原有英文别名表及完整回答匹配。","","|配置|两个都对|单框|换框改答|","|---|---:|---:|---:|"]
    for k,r in s["rates"].items():
        lines.append(f"|{k}|{r['both']:.2f}|{r['single']:.2f}|{r['changed']:.2f}|")
    lines+=["","表 2　按原图配对的差值与 95% 区间，单位为百分点。","","|比较|两个都对|单框|","|---|---:|---:|"]
    for k,r in s["effects"].items():
        lines.append("|"+k+"|"+"|".join(f"{d:+.2f} [{l:+.2f}, {h:+.2f}]" for d,l,h in r.values())+"|")
    lines+=["","crop 为冻结基座读标注框，matched 和 swapped 均在整图上评测。COCO128 曾参与历史评估，类别名有同义词，框可能重叠。只验证已知框下的读数迁移，未测试自然语言定位。",""]
    publish(ROOT,{"report.md":"\n".join(lines),"summary.json":json.dumps(s,indent=2),"per_group.csv":csv_text(rows)})
