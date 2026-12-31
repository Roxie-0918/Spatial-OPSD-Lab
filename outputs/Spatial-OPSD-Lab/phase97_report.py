"""Development ranking of frozen signals, audited from per-board first-token records."""
import math
import json
from statistics import mean
from phase96_report import (KEYS,LAB,R,ROOT as PREV,source,panels,verified,read,sha,
                            require,score,VIEWS,csv_text,publish)

ROOT=R/"phase97-01"
SIGNALS=["entropy","vis","teacher","spatial"]


def auc(positive,negative):
    if not positive or not negative:
        return None
    return sum((x>y)+.5*(x==y) for x in positive for y in negative)/len(positive)/len(negative)


def analyze():
    dev=panels()["dev"]
    plan=read(ROOT/"protocol.json")
    require(plan["script"]==sha(LAB/"phase97_probe.py") and plan["source"]==sha(PREV/"protocol.json")
            and plan["models"]==KEYS and plan["scores"]==SIGNALS,"Protocol")
    summary=[]
    detail=[]
    grays=[]
    for key in KEYS:
        rows=verified(ROOT,key,source(key))
        require([(int(r["id"]),r["order"]) for r in rows]==[(i,o) for i in range(40) for o in "HV"],"Dev rows")
        gray={}
        for row in rows:
            d=dev[int(row["id"])]
            hit=score(d,row)
            pos=d["places"][0]
            gkey=(pos,row["order"])
            g={k:row[k] for k in ("gray_p","gray_top","gray_mass","gray_conditional")}
            require(gray.setdefault(gkey,g)==g,"Repeated gray template mismatch")
            for k in ("teacher","rgb_p","gray_p","gray_mass","gray_conditional","tv_target","tv_row","tv_column","tv_opposite"):
                require(0<=float(row[k])<=1.00001,k)
            vals={k:float(row[k]) for k in SIGNALS}
            require(all(math.isfinite(v) for v in vals.values()) and vals["entropy"]>=0 and vals["vis"]>=0,"Score")
            require(abs(vals["spatial"]-float(row["tv_target"])+mean(float(row["tv_"+v]) for v in VIEWS[2:]))<1e-5,"TV")
            detail.append(dict(key=key,id=d["id"],order=row["order"],correct=hit["hit"],target=hit["target"],
                 wrong=sum(hit[v] for v in VIEWS[2:]),teacher_hit=int(row["teacher_raw"]==d["grid"][pos]),**vals))
        for (pos,order),g in gray.items():
            grays.append(dict(key=key,pos=pos,order=order,**g))
        require(len(gray)==8,"Gray")
        part=detail[-80:]
        pos=[v for v in part if v["target"]]
        wrong=[v for v in part if v["wrong"]]
        others=[v for v in part if not v["target"]]
        def compare(negative):
            return {s:auc([v[s] for v in pos],[v[s] for v in negative]) for s in SIGNALS}
        summary.append(dict(model=key,target=len(pos),wrong=len(wrong),other=len(others)-len(wrong),
                auc=compare(wrong),all_auc=compare(others),teacher_correct=sum(v["teacher_hit"] for v in part[::2]),
                high_gray=sum(float(g["gray_p"])>=.8 and g["gray_top"] in list("0123456789") for g in gray.values()),
                conditional=sum(float(g["gray_conditional"])>=.8 for g in gray.values()),
                mass=mean(float(g["gray_mass"]) for g in gray.values())))
    return summary,detail,grays


def within_route(part,dev):
    # Use only positive/negative pairs from the very same direction prompt.
    comparisons=[]
    for j,x in enumerate(part):
        if not x["target"]:
            continue
        for y in part:
            if y["wrong"] and x["order"]==y["order"] and dev[x["id"]]["places"][0]==dev[y["id"]]["places"][0]:
                comparisons.append((x,y))
    return dict(model=part[0]["key"],pairs=len(comparisons),**{s:mean(
        (x[s]>y[s])+.5*(x[s]==y[s]) for x,y in comparisons) if comparisons else None for s in SIGNALS})


def build():
    stats,detail,grays=analyze()
    def fmt(v):
        return "—" if v is None else f"{v:.3f}"
    def avg(s):
        return mean(v["auc"][s] for v in stats[1:] if v["auc"][s] is not None)
    lines=["# Phase 9.7　哪些分数更能区分正确与错误的位置依赖？","",
       "六组 LoRA 各自计算 AUC 后取均值，"+"、".join(k+" "+fmt(avg(s)) for k,s in zip(
       ["学生熵","原图与灰图 KL","教师置信度","空间敏感度差"],SIGNALS))+"。这是独立开发集上的描述性比较。","",
       "每个模型测 40 张新图 × 两种顺序。干预标签来自单角替换。模型原来报出某个角的数字，替换后又报出该角新数字，称为跟随。主要比较跟随目标与跟随任一错误角。其余结果单列，另在统计文件给出目标对其余全部的 AUC。只看全词表首个自由回答 token。","",
       "表 1　正例为跟随目标，负例为跟随错误角。AUC 为随机取一正一负时正例分数更高的概率，平分计半。","",
       "|模型|正例|负例|其他|熵|原图–灰图 KL|教师置信度|空间差|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in stats:
        lines.append(f"|{r['model']}|{r['target']}|{r['wrong']}|{r['other']}|"+"|".join(fmt(r['auc'][s]) for s in SIGNALS)+"|")
    lines+=["","学生熵越高表示越不确定，此处保留原始方向。KL 为全词表 KL(原图 ‖ 灰图)。教师是关闭 LoRA 的基座，已知行列，置信度为全词表最大概率。空间差用空白遮挡而非替换数字计算，取目标遮挡前后分布的总变差距离减去三个干扰角的平均值。它利用由指令推导的位置，部署时需额外前向。该分数与跟随指标共享原图预测，不能据此推断训练效果。","",
        f"教师在 40 张开发图上命中 {stats[0]['teacher_correct']} 张。相同教师分数配不同学生，正负样本分组也会变化。","",
        "表 2　纯灰图只有八种不同提示。阈值为 0.8。全词表列要求最高概率项是数字，条件列在十个数字中重新归一化。","",
        "|模型|全词表高置信数字 / 8|条件高置信 / 8|数字概率质量均值|","|---|---:|---:|---:|"]
    for r in stats:
        lines.append(f"|{r['model']}|{r['high_gray']}|{r['conditional']}|{r['mass']:.4f}|")
    dev=panels()["dev"]
    local=[within_route([x for x in detail if x["key"]==k],dev) for k in KEYS]
    lines+=["","灰图仍有视觉输入，且提示要求只答数字。这是强制作答诊断，不测拒答率。不同种子和两种指令共享底图，未把各行当作独立重复实验。","",
        "## 追加检查","",
        f"如果把未跟随任何角的样本也放入负例，空间差的六组 LoRA 平均 AUC 为 {mean(x['all_auc']['spatial'] for x in stats[1:]):.3f}。若把学生熵改成低熵优先，表 1 的六组平均 AUC 为 {1-avg('entropy'):.3f}。","",
        "另检查是否仅凭提示难度就能区分正负例。下表要求两条记录的移动指令完全相同，再比较分数。每个符合条件的正负组合等权，缺少任一类别的指令没有可比组合。组合数不能作为独立样本量。","",
        "表 3　固定指令后的排序，沿用表 1 的正负定义。","",
        "|模型|可比组合|熵|原图–灰图 KL|教师置信度|空间差|","|---|---:|---:|---:|---:|---:|"]
    for t in local:
        lines.append(f"|{t['model']}|{t['pairs']}|"+"|".join(fmt(t[k]) for k in SIGNALS)+"|")
    lines+=["",
            "[全部统计](summary.json) · [按题分组](ranking.csv) · [去重灰图](gray.csv) · [基座记录](base.csv)"]
    return {"summary.json":json.dumps(stats,indent=2),"ranking.csv":csv_text(detail),"gray.csv":csv_text(grays),"within_route.csv":csv_text(local),
            "report.md":"\n".join(lines)+"\n"}


if __name__=="__main__":
    publish(ROOT,build())
