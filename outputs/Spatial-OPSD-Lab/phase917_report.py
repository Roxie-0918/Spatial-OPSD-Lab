"""First-position audits of reader and route students."""
from phase916_report import manifests,training,layouts,ROOT as OLD,read,sha,require,mean,SEEDS,publish,csv_text
from phase915_report import DEV,boards_for,interval
from phase915_design import positions,verified,inner
from pathlib import Path
import json
ROOT=OLD.parent/"phase917-dev"


def analyze():
    p=read(ROOT/"protocol.json")
    meta=read(ROOT/"results.json")
    require(p["code"]==sha(Path(__file__).with_name("phase917_probe.py")) and meta["protocol"]==sha(ROOT/"protocol.json")
            and meta["predictions"]==sha(ROOT/"predictions.json") and p["previous"]==sha(OLD/"protocol.json")
            and p["source"]==sha(DEV/"base.csv") and p["teacher"]==sha(OLD/"teacher.json"),"Source")
    for k,h in meta["models"].items():
        f=ROOT/k
        m=read(f/"train.json")
        prev=OLD/k.replace("reader","T3")
        require(h==sha(f/"train.json") and m["protocol"]==meta["protocol"] and m["steps"]==sha(f/"steps.json")
            and m["drift"]<=1e-6 and m["initial"]==read(prev/"train.json")["inputs"]["initial"]
            and [r["batch"] for r in read(prev/"steps.json")]==[r["batch"] for r in read(f/"steps.json")],k)
        if (f/"adapter.safetensors").exists():
            require(sha(f/"adapter.safetensors")==m["adapter"],k)
    _,g=manifests()
    training(g["train"])
    train=list(layouts("train",g["train"]))
    dev=boards_for(DEV)
    pos=positions(verified(DEV,"base","base"),len(dev))
    selected=read(OLD/"selection.json")["selected"]
    teachers=read(OLD/"teacher.json")
    from phase99_audit import TRAIN, ROOT as GATE, train_labels
    post=read(GATE/"posthoc.json")
    ids=train_labels(read(TRAIN/"split.json")["train"],post)
    code={r["gold"]:ids[r["id"]] for r in post["labels"]}
    results={}
    rows=[]
    for model,sets in read(ROOT/"predictions.json").items():
        for name,records in sets.items():
            fit=name.startswith("train")
            valid=selected if fit else [i for i in range(48) if name!="dev-predicted" or pos[i]!=None]
            require([(r["id"],r["v"]) for r in records]==[(i,v) for i in valid for v in range(2 if fit else 3)],name)
            index={(r["id"],r["v"]):r["token"] for r in records}
            pairs=[]
            for i in selected if fit else range(48):
                b=(train if fit else dev)[i]
                a,y,c=[index.get((i,v)) for v in range(3)]
                gold=code[b["digits"][b["target"]]]
                hit=int((a,y)==(gold,code[b["new"]]))
                pairs.append(dict(id=i,model=model,mode=name,length=len(b["moves"]),inner=int(inner(b["target"])),
                                 both=hit,robust=int(hit and c==gold) if not fit else ""))
            rows+=pairs
            r=dict(n=len(pairs),both=sum(t["both"] for t in pairs))
            if fit:
                r.update(kl=mean(t["kl"] for t in records),match=sum(t["token"]==s["teachers"]["T3"]["token"]
                         for t,s in zip(records,teachers,strict=True)))
            else:
                r.update(robust=sum(t["robust"] for t in pairs))
            results[model+"_"+name]=r
    effects={}
    for name in ("dev-route","dev-reader","dev-predicted"):
        blocks=[]
        for i in range(48):
            subset=[r for r in rows if r["mode"]==name and r["id"]==i]
            base,= [r for r in subset if r["model"]=="base"]
            blocks.append([dict(r,ref=base["both"]) for r in subset if r["model"]!="base"])
        effects[name]=interval(blocks,"both","ref")
    return dict(scores=results,effects=effects),rows


if __name__=="__main__":
    stats,rows=analyze()
    lines=["# Phase 9.17　首回答位置拟合诊断","","同一裁图教师、相同训练对和更新顺序。route 组输入移动指令，reader 组训练输入程序行列，predicted 使用冻结基座先前输出的行列。","","表 1　首 token 两图正确组数。训练 120 对，开发 48 组。匹配按训练单图 240 张计。","","|模型与输入|两图|三图|教师匹配|平均 KL|","|---|---:|---:|---:|---:|"]
    for k,r in stats["scores"].items():
        lines.append(f"|{k}|{r['both']}|{r.get('robust','—')}|{r.get('match','—')}|{round(r['kl'],3) if 'kl' in r else '—'}|")
    lines+=["","表 2　开发集学生减同输入基座的两图差值和配对区间，单位为百分点。","","|输入|差值|95% 区间|","|---|---:|---:|"]
    for k,(d,l,h) in stats["effects"].items():
        lines.append(f"|{k}|{d}|[{l}, {h}]|")
    lines+=["","不要求 EOS。开发集复用 9.15，预测坐标无法解析计错。坐标读数是独立诊断，推理阶段仍需转交坐标。",""]
    publish(ROOT,{"report.md":"\n".join(lines),"summary.json":json.dumps(stats,indent=2),"per_group.csv":csv_text(rows)})
