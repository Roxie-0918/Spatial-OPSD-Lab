"""Recompute Phase 9.4 from the text artifacts. Standard library only."""
import argparse
import json
import random
from collections import Counter,defaultdict
from statistics import mean
from phase9_report import SEEDS, R, TRAIN, OUT, LAB, csv_text, csv_rows, require, sha, read, assess

D=R/"phase94-01"
NAMES={"base":"基座","original":"同对同序","mixed":"同对异序","dual":"每图双序"}
TASKS={"short":"两步","detour":"绕行四步","side":"三步到边格","outer":"四步到外角"}
KEYS=["base"]+[arm+"-"+s for arm in list(NAMES)[1:] for s in SEEDS]
LABELS={"count":"计数","coco":"镜像定位"}
for size in (3,5):
    for task in TASKS:
        if task=="outer" and size==3:
            continue
        LABELS[f"{size}-{task}"]=f"{size}×{size} {TASKS[task]}"
        if task!="detour":
            LABELS[f"{size}-{task}-coord"]=f"{size}×{size} {TASKS[task]}终点直读"


def weight(key):
    if key=="base":
        return "base"
    arm,seed=key.split("-")
    src={"original":TRAIN if seed=="913" else R/("phase9-route-"+seed),
         "mixed":R/"phase92-01"/seed,"dual":R/"phase93-01"/seed}[arm]
    return read(src/"train.json")["weights"]


def logs(task,ids,source):
    protocol=D/(task+".json")
    cfg=read(protocol)
    keys=KEYS[4:] if task=="count" else KEYS
    require(cfg["source"]==source and cfg["script"]==sha(LAB/"phase94_infer.py") and
            cfg["predict"]==sha(LAB/"phase9_infer.py") and cfg["greedy"] and cfg["n"]==len(ids)
            and cfg["weights"]=={k:weight(k) for k in keys} and
            (cfg["batch"],cfg["limit"])==((4,8) if task=="count" else (8,6)),task)
    runs={}
    for key in keys:
        p=D/f"{task}-{key}.csv"
        info=read(p.with_suffix(".json"))
        require(sha(protocol)==info["protocol"] and sha(p)==info["csv"],key)
        data=csv_rows(p)
        runs[key]={r["id"]:r["raw"] for r in data}
        require(runs[key].keys()==ids and len(data)==len(ids),key)
    return runs


def real(task):
    src=R/("phase9-count-01" if task=="count" else "phase9-horizontal-01")
    path=src/"scores.csv"
    require(sha(path)==read(src/"verified.json")["scores"],task)
    ref={r["id"]:r for r in csv_rows(path) if r["arm"]=="base"}
    if task=="count":
        hist=OUT/"retention.csv"
        require(len(ref)==491 and sha(hist)==(OUT/"retention.sha256").read_text().strip(),"Count")
        runs=logs(task,ref.keys(),sha(path))
        runs["base"]={i:r["rgb"] for i,r in ref.items()}
        source=csv_rows(hist)
        require(len(source)==3*491,"Old count")
        for s in SEEDS:
            key="original-"+s
            digest=weight(key)
            runs[key]={r["id"]:r["raw"] for r in source if r["seed"]==s and r["weights"]==digest}
    else:
        cfg=read(D/"coco.json")
        require(sha(D/"coco.csv")==cfg["csv"] and cfg["source"]==sha(path) and
                cfg["script"]==sha(LAB/"phase94_coco.py") and len(ref)==106,"COCO")
        source=csv_rows(D/"coco.csv")
        require(len(source)==1060,"COCO rows")
        runs={}
        for key in KEYS:
            digest=weight(key)
            runs[key]={r["id"]:r["raw"] for r in source if r["weights"]==digest and
                       (r["arm"] if r["seed"]=="-" else r["arm"]+"-"+r["seed"])==key}
    require(all(runs[k].keys()==ref.keys() for k in KEYS),"Real IDs")
    rows=[]
    for uid,r in ref.items():
        rows.append(dict(task=task,id=uid,group=r["image_sha256"] if task=="count" else r["pair"],
                         gold=r["gold"],**{k:runs[k][uid] for k in KEYS}))
    return rows,sum(runs["base"][i]!=r["rgb"] for i,r in ref.items())


def check_manifest(m):
    used=read(TRAIN/"split.json")["glyphs"]
    old=set().union(*used.values(),read(R/"phase92-01/split.json")["new_glyphs"],
                    read(R/"phase93-01/split.json")["glyphs"])
    require(m["script"]==sha(LAB/"phase94_grids.py") and m["seed"]==9401 and m["pairs"]==40 and
            len(old)==3240 and len(m["glyphs"])==len(set(m["glyphs"]))==1000 and
            not old.intersection(m["glyphs"]),"Glyph reuse")
    boards=m["boards"]
    require(len(boards)==len({b["sha"] for b in boards.values()})==200,"Board count")
    for i in range(40):
        for v in "AB":
            inner=boards[f"{i:02d}-3-{v}"]["grid"]
            large=boards[f"{i:02d}-5-{v}"]["grid"]
            require(len(set(inner))==9 and inner=="".join(large[j] for j in (6,7,8,11,12,13,16,17,18)),"Center mismatch")
        for n,var in ((3,"B"),(5,"B"),(5,"C")):
            a,b=[boards[f"{i:02d}-{n}-{v}"]["grid"] for v in ("A",var)]
            require(len(a)==len(b)==n*n and sorted(a)==sorted(b) and sum(x!=y for x,y in zip(a,b))==2,"Swap")
    index={r["id"]:r for r in m["rows"]}
    require(len(index)==len(m["rows"])==960,"Grid IDs")
    for r in index.values():
        n=r["n"]
        y=x=n//2
        for move in r["moves"]:
            require(move in ("up","down","left","right"),move)
            x+=(move=="right")-(move=="left")
            y+=(move=="down")-(move=="up")
            require(0<=x<n and 0<=y<n,"Out of range")
        require(y*n+x==r["pos"] and boards[r["board"]]["grid"][r["pos"]]==r["gold"],r["id"])
        if r["task"]=="detour":
            require(index[r["board"]+"-short"]["pos"]==r["pos"],"Changed endpoint")
        if r["task"].endswith("-coord"):
            require(f"row {y+1}, column {x+1} " in r["prompt"],"Coordinates")
        else:
            require([w.rstrip(".,") for w in r["prompt"].split() if w.rstrip(".,") in
                     ("up","down","left","right")]==r["moves"],"Prompt moves")
    return index


def grids():
    m=read(D/"manifest.json")
    index=check_manifest(m)
    runs=logs("grid",index.keys(),sha(D/"manifest.json"))
    rows=[]
    for uid,r in index.items():
        rows.append(dict(task=f"{r['n']}-{r['task']}",id=uid,group=r["pair"],gold=r["gold"],
                         **{k:runs[k][uid] for k in KEYS}))
    return rows,m


def correct(task,row,key):
    if task in ("count","coco"):
        return assess("count" if task=="count" else "x",row[key],row["gold"])[0]
    return row[key]==row["gold"]


def group_scores(rows):
    buckets=defaultdict(list)
    for r in rows:
        buckets[r["task"],r["group"]].append(r)
    obs=defaultdict(dict)
    for (task,group),items in buckets.items():
        if task!="count":
            require(len(items)==2 and items[0]["gold"]!=items[1]["gold"],"Not a counterfactual pair")
            if task=="coco":
                require(sum(int(i["gold"]) for i in items)==1000,"Mirror")
        for k in KEYS:
            hits=[correct(task,r,k) for r in items]
            obs[task,k][group]=(sum(hits) if task=="count" else int(all(hits)),len(items) if task=="count" else 1)
    return obs


def summarize(rows):
    obs=group_scores(rows)
    stats={}
    for task in LABELS:
        items=[r for r in rows if r["task"]==task]
        if task not in ("count","coco"):
            require(Counter(r["gold"] for r in items)==Counter({str(i):8 for i in range(10)}),task)
        stats[task]={}
        for k in KEYS:
            vals=obs[task,k]
            n=sum(v[1] for v in vals.values())
            require(n==dict(count=491,coco=53).get(task,40),task)
            stats[task][k]=dict(n=n,hits=sum(v[0] for v in vals.values()),clusters=len(vals),
                               single=sum(correct(task,r,k) for r in items),images=len(items),
                               changed=sum(r[k]!=r["base"] for r in items))
    return stats,obs


def values(task,arm,obs):
    keys=["base"] if arm=="base" else [f"{arm}-{s}" for s in SEEDS]
    cells=[obs[task,k] for k in keys]
    return {
        i:(sum(c[i][0] for c in cells)/len(cells),cells[0][i][1]) for i in cells[0]}


def interval(a,b):
    require(a.keys()==b.keys() and all(a[i][1]==b[i][1] for i in a),"Unpaired")
    data=[(a[i][0]-b[i][0],a[i][1]) for i in sorted(a)]
    rng=random.Random(9417)
    def rate(d):
        num,den=zip(*d)
        return 100*sum(num)/sum(den)
    boot=sorted(rate(rng.choices(data,k=len(data))) for _ in range(5000))
    return dict(delta=round(rate(data),2),low=round(boot[125],2),high=round(boot[4874],2))


def comparisons(obs):
    out=[]
    for task in ("count","coco","3-short","3-detour","3-side","5-short","5-detour","5-side","5-outer"):
        for arm in ("original","mixed","dual"):
            out.append(dict(a=task,b=task,arm=arm,reference="base",
                            **interval(values(task,arm,obs),values(task,"base",obs))))
    for arm in NAMES:
        for a,b in (("3-detour","3-short"),("5-detour","5-short"),("5-short","3-short")):
            out.append(dict(a=a,b=b,arm=arm,reference=arm,**interval(values(a,arm,obs),values(b,arm,obs))))
    return out


def corner(m,rows):
    plan=D/"corner-plan.json"
    cfg=read(plan)
    meta=read(D/"corner.json")
    require(cfg["source"]==sha(D/"manifest.json") and cfg["script"]==sha(LAB/"phase94_corner.py")
            and sha(plan)==meta["plan"] and sha(D/"corner.csv")==meta["csv"],"Corner audit")
    data=csv_rows(D/"corner.csv")
    preds={}
    weights={k:weight(k) for k in KEYS}
    for r in data:
        k=r["arm"] if r["seed"]=="-" else r["arm"]+"-"+r["seed"]
        require(weights[k]==r["weights"],k)
        preds[k,r["id"]]=r["raw"]
    require(len(preds)==len(data)==800,"Missing intervention")
    lookup={r["id"]:r for r in rows}
    examples=[]
    results={}
    for k in KEYS:
        n=change=follow=both=repeat=0
        for i in range(40):
            a,c=[f"{i:02d}-5-{v}" for v in "AC"]
            grid,alt=(m["boards"][uid]["grid"] for uid in (a,c))
            pair=lookup[a+"-short"]
            left,right=[lookup[uid+"-outer"]["gold"] for uid in (a,c)]
            y=pair["gold"]
            require([j for j in range(25) if grid[j]!=alt[j]] in ([0,24],[4,20]) and
                    left!=right and pair["group"]==i,"Corner swap")
            p,q=preds[k,a],preds[k,c]
            repeat+=int(p==pair[k])
            ok=y not in (left,right)
            n+=ok
            change+=p!=q
            both+=ok and p==q==y
            follow+=ok and p==left and q==right
            examples.append(dict(pair=i,model=k,gold=y,cornerA=left,cornerC=right,
                                 answerA=p,answerC=q,eligible=int(ok),follow=int(ok and p==left and q==right)))
        results[k]=dict(n=n,change=change,follow=follow,both=both,repeat=repeat)
    return results,examples



def confirmation(m):
    p=D/"confirm-plan.json"
    plan,meta=read(p),read(D/"confirm.json")
    glyphs=set(plan["glyphs"])
    old=read(TRAIN/"split.json")["glyphs"]
    prior=set().union(*old.values(),read(R/"phase92-01/split.json")["new_glyphs"],
                      read(R/"phase93-01/split.json")["glyphs"],m["glyphs"])
    require(len(prior)==4240 and len(glyphs)==1000 and not glyphs.intersection(prior) and
            plan["script"]==sha(LAB/"phase94_confirm.py") and plan["seed"]==9497 and
            sha(p)==meta["plan"] and sha(D/"confirm.csv")==meta["csv"],"Independent set")
    index={r["id"]:r for r in plan["records"]}
    require(len(index)==len(set(r["image"] for r in index.values()))==160,"Independent grid count")
    preds={}
    hashes={k:weight(k) for k in KEYS}
    rows=csv_rows(D/"confirm.csv")
    for r in rows:
        key=r["arm"] if r["seed"]=="-" else r["arm"]+"-"+r["seed"]
        require(hashes[key]==r["weights"],"Independent model")
        preds[key,r["id"]]=r["raw"]
    require(len(preds)==len(rows)==1600,"Independent rows")
    summary={}
    trace=[]
    flags={}
    for key in KEYS:
        stats=Counter()
        flags[key]={}
        for i in range(40):
            prefix=f"{i:02d}-"
            a=index[prefix+"initial"]
            p=preds[key,a["id"]]
            y=1 if "up" in a["moves"] else 3
            x=1 if "left" in a["moves"] else 3
            require(a["inner"]==y*5+x and a["outer"]==(y-1)*10+(x-1)*2 and
                    {a["outer"],24-a["outer"],a["other"],24-a["other"]}=={0,4,20,24},"Displacement")
            require(len({a["grid"][j] for mode in ("inner","outer","other") for j in
                         (a[mode],24-a[mode])})==6,"Ambiguous intervention")
            record=dict(pair=i,model=key,start=p,gold=a["grid"][a["inner"]],outer_start=a["grid"][a["outer"]])
            for mode in ("outer","other","inner"):
                b=index[prefix+mode]
                pos=a[mode]
                grid=list(a["grid"])
                grid[pos],grid[24-pos]=grid[24-pos],grid[pos]
                require("".join(grid)==b["grid"] and a["prompt"]==b["prompt"],"Nonlocal edit")
                q=preds[key,b["id"]]
                follow=int(p==a["grid"][pos] and q==b["grid"][pos])
                stats[mode+"_follow"]+=follow
                stats[mode+"_change"]+=int(p!=q)
                record[mode+"_answer"]=q
                record[mode+"_new"]=b["grid"][pos]
                if mode=="outer":
                    flags[key][i]=follow
            trace.append(record)
        summary[key]=dict(stats)
    a={i:(mean(flags["dual-"+s][i] for s in SEEDS),1) for i in range(40)}
    b={i:(flags["base"][i],1) for i in range(40)}
    return dict(scores=summary,contrast=interval(a,b)),trace


def hits(stats,task,arm):
    return [stats[task][k]["hits"] for k in KEYS if k.split("-")[0]==arm]


def rates(stats,task,arm):
    return mean(hits(stats,task,arm))*100/stats[task]["base"]["n"]


def fmt(v):
    return f"{v:.1f}%"


def markdown(s):
    stats=s["scores"]
    lines=["# Phase 9.4　会找角落，能否走对路径？","",
           "[逐图对照](index.html) · [全部预测](predictions.csv) · [外角干预](corner_pairs.csv) · [配对差值](intervals.csv) · [统计结果](summary.json)","",
           "在同一张图上，走两步和绕行四步到达同一格，正确数字不变。每个任务再交换两个数字，只有前后两张图都答对才记为一对成功。这样可以排除始终回答同一个数字的策略。","",
           f"**主要发现**　每图双序模型在 3×3 两步题上的成对正确率为 {fmt(rates(stats,'3-short','dual'))}，绕行四步后为 {fmt(rates(stats,'3-detour','dual'))}。到了 5×5，走相同两步应停在内圈，成对正确率为 {fmt(rates(stats,'5-short','dual'))}。独立干预中，该模型跟随错误外角的比例比基座高 {s['confirm']['contrast']['delta']:.2f} 个百分点。训练收益主要出现在终点为角落的任务，不能推广为通用路径推理提升。","",
           "## 1　路径长度和网格大小","",
           "表 1　每个条件 40 对。基座是一轮结果，其余列为三个训练种子的平均成对正确率。最后一列是同一终点直接给行列时基座的成对正确率。","",
           "|任务|基座|同对同序|同对异序|每图双序|基座读行列|","|---|---:|---:|---:|---:|---:|"]
    for k in LABELS:
        if k in ("count","coco") or "coord" in k:
            continue
        direct=k.replace("detour","short")+"-coord"
        lines.append("|"+LABELS[k]+"|"+"|".join(fmt(rates(stats,k,a)) for a in NAMES)+"|"+fmt(rates(stats,direct,"base"))+"|")
    lines+=["","同图比较中，两步与绕行四步共用终点。例如先上后左，与先下、左、上、上都落在中心的左上方。三步题的终点在中心相邻格，外角题的终点在 5×5 边界，两者均同时改变了移动模式和目标位置，不能归因于步数。","",
            "表 2　同一批图上，绕行四步减两步的成对正确率差值，单位为百分点。括号为配对重采样 95% 区间。","",
            "|训练条件|3×3|5×5|","|---|---:|---:|"]
    def ci(r):
        return f"{r['delta']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]"
    for a in NAMES:
        vals=[ci(r) for r in s["intervals"] if r["arm"]==a==r["reference"] and "detour" in r["a"]]
        lines.append("|"+NAMES[a]+"|"+"|".join(vals)+"|")
    lines+=["","5×5 保留 3×3 中心九个字形及其像素大小，外圈加入 16 个字形。画布从 336 增至 560 像素，外圈允许重复数字。目标对应的是数字，读到另一个同值格也可能得分。维度、图像分辨率、重复数字与干扰数量同时变化。","",
            "## 2　模型会跟着外角改答吗？","",
            "这是看到主实验后追加的探索性检验。固定 5×5 的两步指令，只交换同方向外角与对角的数字。内圈目标和正确答案都不变。排除外角任一数字恰好等于正确答案的图对，再检查两次回答是否都追随同方向外角。","",
            "表 3　按种子 913、916、917 列出次数。基座只跑一次。重测一致指未干预图片与主实验回答相同。","",
            "|模型|任意改答 / 40|两次都跟随外角 / "+str(s["corner"]["base"]["n"])+"|两次都正确 / "+str(s["corner"]["base"]["n"])+"|重测一致 / 40|",
            "|---|---:|---:|---:|---:|"]
    for a in NAMES:
        parts=[s["corner"][k] for k in KEYS if k.split("-")[0]==a]
        lines.append("|"+NAMES[a]+"|"+"|".join(" / ".join(str(x[k]) for x in parts) for k in ("change","follow","both","repeat"))+"|")
    lines+=["","追随外角是行为证据，不能据此声称观察到了内部注意力。两次输入同时改变两个对角，其他格子仍可能与角落同值。追加检验复用了本批图片，结论需要在新样本重复。","",
            "### 换 1,000 个新字形再检验","",
            "固定每条两步指令，用 40 张全新底图各生成三种干预图。分别交换同方向外角与对角、另外两个外角、内圈目标与对格。六个被干预位置的数字互不相同，各位置的目标数字均衡。跟随要求两次都说出被交换位置的数字。只有内圈目标交换时正确答案才会变化。","",
            "表 4　独立复核。每格分母均为 40。按 913、916、917 顺序列出各模型的次数。[逐组对照](confirm_pairs.csv)","",
            "|模型|跟随同方向外角|跟随正确内格|交换同方向外角后改答|交换无关两角后改答|交换内格后改答|",
            "|---|---:|---:|---:|---:|---:|"]
    for a in NAMES:
        parts=[s["confirm"]["scores"][k] for k in KEYS if k.split("-")[0]==a]
        lines.append("|"+NAMES[a]+"|"+"|".join(" / ".join(str(x[k]) for x in parts) for k in ("outer_follow","inner_follow","outer_change","other_change","inner_change"))+"|")
    lines+=["","预先指定的外角跟随率差值（每图双序减基座，百分点，括号内为配对重采样 95% 区间）为 "+ci(s["confirm"]["contrast"])+"。仅代表这一类合成指令与网格。","",
            "## 3　真实照片上的能力是否保留？","",
            "表 5　按相同顺序列出各种子答对数。计数要求数字值完全正确。定位仅输出物体横坐标，范围 0–1000，允许误差 100，镜像前后都命中才算一对。","",
            "|模型|CountBenchQA / 491|计数相对基座差值及区间（百分点）|COCO 单张 / 106|COCO 镜像对 / 53|",
            "|---|---:|---:|---:|---:|"]
    for a in NAMES:
        counts=[" / ".join(map(str,hits(stats,k,a))) for k in ("count","coco")]
        one=" / ".join(str(stats["coco"][k]["single"]) for k in KEYS if k.split("-")[0]==a)
        diff=next((ci(r) for r in s["intervals"] if r["a"]=="count" and r["arm"]==a),"—")
        lines.append(f"|{NAMES[a]}|{counts[0]}|{diff}|{one}|{counts[1]}|")
    lines+=["","表 6　按目标的真实位置拆开定位命中数。每张照片的原图和镜像各贡献一次，共 53 个左侧目标和 53 个右侧目标。","",
            "|模型|左侧 / 53|右侧 / 53|","|---|---:|---:|"]
    for a in NAMES:
        parts=[s["coco_sides"][k] for k in KEYS if k.split("-")[0]==a]
        lines.append("|"+NAMES[a]+"|"+"|".join(" / ".join(str(x[k]) for x in parts) for k in ("left","right"))+"|")
    lines+=["",f"沿用 Phase 9 的基座和同对同序计数日志，新跑同对异序、每图双序六组。COCO128 重跑全部组，基座与历史原文有 {s['coco_repeat_changes']} 条不同。仅检验固定样本上的能力保留，无法据此推断普遍的真实场景提升。","",
            "## 4　设计与边界","",
            "- 全部使用 Qwen3-VL-2B-Instruct 冻结权重或已训练的最终 LoRA。问题不提供候选项，贪心解码。每个测试任务均未用于本阶段训练或选权重。",
            "- 新网格使用 1,000 个不同的 MNIST 字形，排除了此前 3,240 个字形。每个条件 80 张图中的目标数字各出现 8 次。配对与跨任务有意复用同一批字形，不把各条件相加当成独立样本。",
            f"- 先平均三个种子的配对差值，再按 40 组网格、53 组镜像照片或 {stats['count']['base']['clusters']} 个图像字节哈希有放回抽样 5,000 次。计数按题加权。区间没有覆盖训练随机性的全部来源，也没有校正多重比较。",
            "- 网格原始输出每组 960 条。汇总中的 hits 为完整图对数（计数按题），single 为单张答对数。外角干预单列，不计入主实验。","",
            "## 附表　每组的成对正确数","",
            "|任务|分母|基座|同对同序|同对异序|每图双序|","|---|---:|---:|---:|---:|---:|"]
    for k in LABELS:
        if k in ("count","coco"):
            continue
        lines.append("|"+LABELS[k]+"|40|"+"|".join(" / ".join(map(str,hits(stats,k,a))) for a in NAMES)+"|")
    lines+=["","## 附表　网格单张答对数","",
            "|任务|分母|基座|同对同序|同对异序|每图双序|","|---|---:|---:|---:|---:|---:|"]
    for task in LABELS:
        if task in ("count","coco"):
            continue
        cells=[" / ".join(str(stats[task][k]["single"]) for k in KEYS if k.split("-")[0]==a) for a in NAMES]
        lines.append("|"+LABELS[task]+"|80|"+"|".join(cells)+"|")
    return "\n".join(lines)+"\n"


def build():
    rows,m=grids()
    counts,_=real("count")
    photos,changes=real("coco")
    allrows=counts+photos+rows
    stats,obs=summarize(allrows)
    extra,ex=corner(m,rows)
    confirm,trace=confirmation(m)
    s=dict(scores=stats,intervals=comparisons(obs),corner=extra,coco_repeat_changes=changes,confirm=confirm)
    s["coco_sides"]={k:{side:sum(correct("coco",r,k) for r in photos if (int(r["gold"])<500)==(side=="left"))
                       for side in ("left","right")} for k in KEYS}
    payload=dict(confirmation={r["id"]:r for r in read(D/"confirm-plan.json")["records"]},
                 trace={r["model"]+"-"+str(r["pair"]):r for r in trace},
                 boards={i:b["grid"] for i,b in m["boards"].items()},
                 data={r["id"]:dict(**r,moves=q["moves"],pos=q["pos"]) for r,q in zip(rows,m["rows"],strict=True)},
                 corner={r["model"]+"-"+str(r["pair"]):r for r in ex},models=KEYS,
                 rates={k:[round(rates(stats,k,a),1) for a in NAMES] for k in LABELS})
    view=(LAB/"phase94_view.html").read_text(encoding="utf-8")
    return {"report.md":markdown(s),"summary.json":json.dumps(s,ensure_ascii=False,indent=2)+"\n",
            "predictions.csv":csv_text(allrows),"intervals.csv":csv_text(s["intervals"]),
            "corner_pairs.csv":csv_text(ex),"confirm_pairs.csv":csv_text(trace),
            "index.html":view.replace("@@DATA@@",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    for filename,content in build().items():
        path=D/filename
        if args.check:
            require(path.read_bytes()==content.encode("utf-8"),filename)
        else:
            path.write_bytes(content.encode("utf-8"))
    print("Phase 9.4 verified: 491 count, 53 mirror pairs, 40 grid families, paired corner intervention.")
