"""Audit paired 5x5 and 7x7 panels without torch."""
from pathlib import Path
import json
from statistics import mean
from phase916_design import ROOT as TRAIN,OLD,DEV,SEEDS,prior,paths,routes,endpoint,sha,read,require
from phase915_report import inner,interval
from phase96_report import publish,csv_text
from phase99_audit import TRAIN as ORIG,ROOT as GATE,train_labels
ROOT=TRAIN.parent/"phase921-size"


def analyze():
    p=read(ROOT/"protocol.json")
    require(p["code"]==sha(Path(__file__).with_name("phase921_run.py")) and
        p["source"]==sha(TRAIN/"protocol.json") and p["manifest"]==sha(ROOT/"manifest.json") and
        p["reader"]==sha(TRAIN.parent/"phase917-dev"/"results.json"),"Source")
    panel=read(ROOT/"manifest.json")
    excluded={tuple(b["moves"]) for d in (OLD,DEV) for b in read(d/"manifest.json")["boards"]}
    group=routes(92101,64,excluded.union(*paths().values()))
    old=prior().union(*(read(TRAIN/(k+".json"))["glyphs"] for k in ("train","test")))
    require(len(set(panel["glyphs"]))==64*51 and not old.intersection(panel["glyphs"]),"Overlap")
    require([tuple(b["path"]) for b in panel["boards"]]==group,"Routes")
    post=read(GATE/"posthoc.json")
    ids=train_labels(read(ORIG/"split.json")["train"],post)
    code={r["gold"]:ids[r["id"]] for r in post["labels"]}
    rows=[]
    summary={}
    for mode in ("route","reader"):
        data=[]
        for n in (5,7):
            name=mode+str(n)
            file=ROOT/(name+".json")
            require(sha(file)==read(ROOT/"hashes.json")[name],name)
            outputs=read(file)
            require(set(outputs)=={"base"}|{("T2" if mode=="route" else "reader")+"-"+s for s in SEEDS},name)
            totals={}
            for k,pred in outputs.items():
                require(len(pred)==192,k)
                for i,b in enumerate(panel["boards"]):
                    z=endpoint(7,b["path"])
                    require(z==b["target"] and b["new"]!=b["digits"][z] and b["control"]!=b["digits"][48-z],"Edit")
                    x,y,c=pred[3*i:3*i+3]
                    gold=code[b["digits"][z]]
                    hit=int(x==gold and y==code[b["new"]])
                    t=dict(model=k,mode=mode,size=n,id=i,length=len(b["path"]),inner=int(inner(endpoint(5,b["path"]))),
                           both=hit,robust=int(hit and c==gold),change=int(x!=y),other=int(x!=c))
                    rows.append(t)
                    data.append(t)
        blocks=[]
        for i in range(64):
            r=[t for t in data if t["id"]==i]
            a=dict(length=r[0]["length"],inner=r[0]["inner"])
            for n in (5,7):
                for model in ("base","student"):
                    subset=[t for t in r if t["size"]==n and (t["model"]=="base")== (model=="base")]
                    for f in ("both","robust"):
                        a[f"{model}{n}_{f}"]=mean(t[f] for t in subset)
            blocks.append([a])
        summary[mode]=dict(rates={k:100*mean(t[0][k] for t in blocks) for k in a if "_" in k},
            delta=interval(blocks,"student7_both","base7_both",92104),
            size=interval(blocks,"student7_both","student5_both",92104))
    return summary,rows


if __name__=="__main__":
    s,rows=analyze()
    lines=["# Phase 9.21　相同中心图案下的尺寸迁移","","64 条新路径。7×7 仅在 5×5 图外增加一圈，中心与终点字形逐像素保持。两图为原图和目标替换图，三图额外替换对面格。只计首个自由 token。","",
        "表 1　每个尺寸同图内平均三种子后计分（%）。route 仅给移动指令，reader 直接提供真行列。","","|输入|模型|5×5 两图|7×7 两图|5×5 三图|7×7 三图|","|---|---|---:|---:|---:|---:|"]
    for k,v in s.items():
        for model in ("base","student"):
            lines.append(f"|{k}|{model}|"+ "|".join(f"{v['rates'][f'{model}{n}_{f}']:.2f}" for f in ("both","robust") for n in (5,7))+"|")
    lines+=["","表 2　两图差值与 95% 配对区间（百分点）。主比较为 route 学生减基座。","","|输入|7×7 学生减基座|学生 7×7 减 5×5|","|---|---:|---:|"]
    for k,r in s.items():
        lines.append("|"+k+"|"+"|".join(f"{d:+.2f} [{l:+.2f}, {h:+.2f}]" for d,l,h in [r["delta"],r["size"]])+"|")
    lines+=["","终点都在中心 5×5 内。reader 使用训练时见过的行列查询格式，属于定位已知的对照。没有成功事件时窄区间不能证明等效。",""]
    publish(ROOT,{"report.md":"\n".join(lines),"summary.json":json.dumps(s,indent=2),"per_group.csv":csv_text(rows)})
