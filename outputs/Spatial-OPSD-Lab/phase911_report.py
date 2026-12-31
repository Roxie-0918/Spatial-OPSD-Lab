"""Replay prompt comparisons on held-out 5x5 single-cell edits."""
import json
from statistics import mean
from collections import Counter
from phase911_design import ROOT,KEYS,CONDITIONS,VIEWS,read,require,SPEC,excluded,layouts,plan,prompt
from phase910_report import paired,interval
from phase96_report import verified,publish,csv_text

LABEL=dict(route="原始指令",size="补充网格大小",start="补充起点行列",both="同时补充大小和起点",coordinate="直接给终点行列")
ARMS={"correction":KEYS[1:],"base":["base"]}
NAMES={"correction":"教师纠错","base":"基座"}


def panel():
    p=plan()
    require(p==read(ROOT/"protocol.json"),"9.11 changed")
    m=read(ROOT/"manifest.json")
    glyphs=m["glyphs"]
    require(len(glyphs)==len(set(glyphs))==SPEC["n"]*26 and not excluded().intersection(glyphs),"9.11 glyphs")
    rows=m["rows"]
    require(len(rows)==SPEC["n"],"Boards")
    images=set()
    for r,layout in zip(rows,layouts(),strict=True):
        require({k:r[k] for k in layout}==layout and set(r["images"])==set(VIEWS),"Layout")
        require(r["new"] not in r["digits"] and all(r["digits"].count(r["digits"][r[v]])==1
                for v in VIEWS[1:]),"Ambiguous substitution")
        images.update(r["images"].values())
    require(len(images)==len(rows)*len(VIEWS),"Repeated image")
    for v in [*VIEWS[1:],"new"]:
        c=Counter((tuple(r["moves"]),r["new"] if v=="new" else r["digits"][r[v]]) for r in rows)
        require(len(c)==80 and set(c.values())=={1},v)
    return rows


def measure(r,d):
    require(set(d)==set(VIEWS),"Missing view")
    ans=d["original"]
    gold=r["digits"][r["target"]]
    valid={v:int(len(s)==1 and s in "0123456789") for v,s in d.items()}
    def follows(v):
        return int(ans==r["digits"][r[v]] and d[v]==r["new"])
    return dict(pair=follows("target"),original=int(ans==gold),edited=int(d["target"]==r["new"]),
                valid=mean(valid.values()),valid_pair=valid["original"]*valid["target"],
                valid_outer=valid["original"]*valid["outer"],
                outer=follows("outer"),control=follows("control"),
                robust=int(follows("target") and d["outer"]==d["control"]==gold),
                target_change=int(ans!=d["target"]),outer_change=int(ans!=d["outer"]),
                control_change=int(ans!=d["control"]))


def predictions(rows):
    table={}
    for k in KEYS:
        source=verified(ROOT,k,plan()["weights"][k])
        expected=[(i,c,v) for i in range(len(rows)) for c in CONDITIONS for v in VIEWS]
        for x,(i,c,v) in zip(source,expected,strict=True):
            require((x["id"],x["order"],x["view"])==(str(i),c,v) and isinstance(x["raw"],str),k)
            table.setdefault((k,i,c),{})[v]=x["raw"]
    return table


def analyze(rows,table):
    stats={}
    detail=[]
    for (k,i,c),answers in table.items():
        r=rows[i]
        stats[k,i,c]=m=measure(r,answers)
        detail.append(dict(model=k,id=i,condition=c,path=" ".join(r["moves"]),prompt=prompt(r,c),
                           gold=r["digits"][r["target"]],new=r["new"],far=r["digits"][r["outer"]],
                           other=r["digits"][r["control"]],**{"raw_"+v:answers[v] for v in VIEWS},**m))
    n=len(rows)
    metrics=list(stats["base",0,"route"])
    def rates(keys,ids):
        return {c:{m:100*mean(stats[k,i,c][m] for k in keys for i in ids) for m in metrics} for c in CONDITIONS}
    arms={a:rates(keys,range(n)) for a,keys in ARMS.items()}
    by_model={k:rates([k],range(n)) for k in KEYS}
    by_path={" ".join(path):rates(KEYS[1:],[i for i,r in enumerate(rows) if r["moves"]==list(path)])
             for path in sorted({tuple(r["moves"]) for r in rows})}
    comparisons=[]
    for a,keys in ARMS.items():
        for c in CONDITIONS[1:]:
            for m in ("pair","outer","robust"):
                delta=[[mean(stats[k,i,c][m]-stats[k,i,"route"][m] for k in keys)] for i in range(n)]
                d,l,h=paired(delta,SPEC["boot_seed"],SPEC["boot"])
                comparisons.append(dict(model=a,condition=c,metric=m,delta=d,low=l,high=h))
    for c in CONDITIONS:
        for m in ("pair","outer","robust"):
            delta=[[mean(stats[k,i,c][m]-stats["base",i,c][m] for k in KEYS[1:])] for i in range(n)]
            d,l,h=paired(delta,SPEC["boot_seed"],SPEC["boot"])
            comparisons.append(dict(model="correction-base",condition=c,metric=m,delta=d,low=l,high=h))
    valid_only={}
    for a,keys in ARMS.items():
        valid_only[a]={}
        for m in ("outer","pair"):
            retained=[(k,i) for k in keys for i in range(n)
                      if all(stats[k,i,c]["valid_"+m] for c in ("route","both"))]
            valid_only[a][m]=dict(total=len(keys)*n,retained=len(retained),
                **{c:sum(stats[k,i,c][m] for k,i in retained) for c in ("route","both")})
    return dict(arms=arms,by_model=by_model,by_path=by_path,comparisons=comparisons,valid_only=valid_only,
                outputs=len(detail)*len(VIEWS),peak=max(read(ROOT/(k+".json"))["peak"] for k in KEYS)),detail


def markdown(x):
    arms=x["arms"]
    def diff(a,c,m):
        r=next(v for v in x["comparisons"] if (v["model"],v["condition"],v["metric"])==(a,c,m))
        return interval([r[k] for k in ("delta","low","high")])
    p=arms["correction"]
    effect=diff("correction","both","pair")
    lines=["# Phase 9.11　写清网格大小和起点，能让模型停在内圈吗？","",
           f"**预设主比较**　80 组 5×5 网格上，纠错组的两图正确率从 {p['route']['pair']:.2f}% 变为 {p['both']['pair']:.2f}%。差值为 {effect} 个百分点（配对 95% 区间）。","",
           "从中心走两步，例如向左一格再向上一格。每组包括原图、仅换目标内格、仅换同方向外角和仅换对面外角四张图。三处原数字都只出现一次，三个版本使用相同的新数字，原图里没有这个数字。","",
           "表 1　不同提示下的正确率和单格跟随率（%）。前四行提示均不含终点，直接给终点行列为特权对照。","",
           "|模型|提示|原图正确|目标换后正确|两图都对 ↑|跟随错误外角 ↓|跟随对面角 ↓|四图全对 ↑|",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for a,vals in arms.items():
        for c,s in vals.items():
            lines.append("|"+NAMES[a]+"|"+LABEL[c]+"|"+"|".join(f"{s[m]:.2f}" for m in
                         ("original","edited","pair","outer","control","robust"))+"|")
    lines+=["","同一提示下，原图和目标替换图都答对，才算两图都对。若原图报出某个外角数字，单独换这个角后又报出该角新数字，计为跟随这个角。四图全对还要求换两个外角时仍答对。所有指标以全部底图为分母。","",
            "表 2　纠错组三个种子分别计分，单位为答对图组数，每列满分 80。","",
            "|种子|原指令两图|补大小和起点两图|给终点两图|原指令跟随错误外角|原指令跟随对面角|","|---|---:|---:|---:|---:|---:|"]
    for k in KEYS[1:]:
        d=x["by_model"][k]
        lines.append("|"+k.split("-")[1]+"|"+"|".join(str(round(d[c][m]*SPEC["n"]/100)) for c,m in
            [("route","pair"),("both","pair"),("coordinate","pair"),("route","outer"),("route","control")])+"|")
    lines+=["",f"原始指令下，纠错组相对基座的错误外角跟随率差值为 {diff('correction-base','route','outer')} 个百分点。对纠错组，给终点相对原始指令的两图正确率变化为 {diff('correction','coordinate','pair')} 个百分点。二者为探索性对照。","",
            "## 能说明什么","",
            "逐格替换能定位输出对哪个格子的变化敏感。即使给出终点后变好，也无法单凭这一点确定失败发生在哪一层或哪一步。直接给终点改变了推理任务。这里没有新增训练。","",
            f"每条路径 10 组，八条路径共 80 组。用 MNIST 训练分区中项目从未用过的 2,080 个手写字形，与前序 11,400 个字形按像素哈希隔离。没有用这些图更新模型。每条路径的目标、外角、对面角和替换项各自覆盖 0–9。其余格允许重复，数字分布与 9.10 不同。","",
            f"比较基座和三个教师纠错末步适配器，合计 {x['outputs']:,} 条自由回答，最多 6 个 token，严格按单个数字计分，峰值分配显存 {x['peak']:.2f} GiB。每组底图内先对三个种子求均值，再配对重采样 5,000 次。若所有图组差值均为零，退化区间不代表等效。没有比较其他训练方法，也没有校正次要比较的多重性。","",
            "[协议](protocol.json) · [原回答与计分](per_group.csv) · [区间](intervals.csv) · [逐方向与逐种子](summary.json)"]
    pos=lines.index("## 能说明什么")
    lines[pos:pos]=["## 输出格式检查","",
       "补充大小和起点后，部分回答开始写解释，在 6 个 token 上限内没有直接交出单个数字。主分析保留所有无效回答并记错。下面另看两种提示下相关图片都输出单个数字的交集，仅作事后检查。","",
       "表 3　四图合计的单数字输出率，以及只在两种提示下都满足格式的样本上重新计数。","",
       "|模型|原指令格式有效|补大小和起点格式有效|外角可比组数|跟随外角，前 → 后|目标可比组数|两图都对，前 → 后|",
       "|---|---:|---:|---:|---:|---:|---:|"]
    pos=lines.index("## 能说明什么")
    for a,v in x["valid_only"].items():
        f,t=v["outer"],v["pair"]
        lines.insert(pos,f"|{NAMES[a]}|{arms[a]['route']['valid']:.2f}%|{arms[a]['both']['valid']:.2f}%|"
                         f"{f['retained']}/{f['total']}|{f['route']} → {f['both']}|"
                         f"{t['retained']}/{t['total']}|{t['route']} → {t['both']}|")
        pos+=1
    lines[pos:pos]=["","纠错组的组数按底图和种子的组合计数，不能当成独立图组。筛选条件受模型输出影响，不能替代预设主比较。",""]
    return "\n".join(lines)+"\n"


def build():
    rows=panel()
    x,detail=analyze(rows,predictions(rows))
    return {"summary.json":json.dumps(x,indent=2),"report.md":markdown(x),
            "per_group.csv":csv_text(detail),"intervals.csv":csv_text(x["comparisons"])}


if __name__=="__main__":
    publish(ROOT,build())
