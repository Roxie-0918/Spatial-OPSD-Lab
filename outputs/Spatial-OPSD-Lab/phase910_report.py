"""Transfer and retention. Rebuild from raw responses using Python's standard library."""
import json
import random
from collections import defaultdict
from statistics import mean
from phase910_audit import records
from phase910_design import ROOT,SPEC,MODELS,SEEDS,read,require
from phase9_report import assess,csv_text
from phase96_report import interval,publish
from phase99_report import group,LABEL

TASKS={"g3_short":"3×3 两步","g3_side":"3×3 三步到边格","g3_detour":"3×3 四步绕行",
       "g5_short":"5×5 两步到内圈","g5_side":"5×5 三步到内圈边格","g5_detour":"5×5 四步绕到内圈",
       "g5_outer":"5×5 四步到外角","g5_coordinate":"5×5 直接给终点行列",
       "nyu":"NYU 双语序","coco":"COCO128 原图与镜像","count":"CountBenchQA 单题"}
PAIRS=[("correction","uniform"),("inverse","uniform"),("correction","inverse"),
       ("correction","base"),("uniform","base"),("spatial","uniform")]


def paired(blocks,seed,rounds=5000):
    """Each block is a whole scene/image, with one or more question-level differences."""
    total=[sum(g) for g in blocks]
    sizes=list(map(len,blocks))
    require(sizes and min(sizes)>0 and rounds>=100,"Empty block or too few draws")
    point=sum(total)/sum(sizes)
    ratios=[s/n for s,n in zip(total,sizes,strict=True)]
    if min(ratios)==max(ratios):
        return [round(100*point,2)]*3
    rng=random.Random(seed)
    n=len(sizes)
    if min(sizes)==max(sizes):
        draws=sorted(sum(rng.choices(ratios,k=n))/n for _ in range(rounds))
    else:
        draws=[]
        for _ in range(rounds):
            indices=rng.choices(range(n),k=n)
            draws.append(sum(map(total.__getitem__,indices))/sum(map(sizes.__getitem__,indices)))
        draws.sort()
    return [round(100*v,2) or 0.0 for v in (point,draws[rounds//40],draws[-1-rounds//40])]


def units(rows):
    out=defaultdict(dict)
    for r in rows:
        task=r["task"]
        unit=r["id"] if task=="count" else r["group"]
        d=out[task,unit]
        require(r["view"] not in d,r["id"])
        d[r["view"]]=r
    return out


def measure(task,d,key):
    views={"count":["single"],"nyu":["orig","swap"],"coco":["orig","mirror"],
           "g5_outer":["A","C"]}.get(task,["A","B"])
    require(set(d)==set(views+["C"]*(task=="g5_short")),task)
    kind={"nyu":"name","coco":"x"}.get(task,task)
    rows=[d[v] for v in views]
    scores=[assess(kind,r[key],r["gold"]) for r in rows]
    return dict(success=int(all(x[0] for x in scores)),single=mean(int(x[0]) for x in scores),
                valid=mean(int(x[2]) for x in scores),first=int(scores[0][0]),last=int(scores[-1][0]),
                changed=mean(int(r[key]!=r["base"]) for r in rows))


def outer(d,far,key):
    require(d["A"]["gold"]==d["C"]["gold"] and
            len({d["A"]["gold"],far["A"]["gold"],far["C"]["gold"]})==3,"Outer control")
    return dict(follow=int(all(d[v][key]==far[v]["gold"] for v in "AC")),
                retain=int(all(d[v][key]==d[v]["gold"] for v in "AC")),
                changed_outer=int(d["A"][key]!=d["C"][key]),changed_target=int(d["A"][key]!=d["B"][key]))


def retention(rows):
    """Post hoc direction of changes. Do not treat seed repeats as new questions."""
    checks={}
    photos=[r for r in rows if r["task"]=="coco"]
    counts=[r for r in rows if r["task"]=="count"]
    for k in MODELS:
        d={}
        for side,sign in (("left",-1),("right",1)):
            part=[r for r in photos if sign*(int(r["gold"])-500)>0]
            require(len(part)==53,side)
            d[side]=sum(assess("x",r[k],r["gold"])[0] for r in part)
        d.update(gain=0,loss=0,lower=0,changes=0)
        for r in counts:
            if r[k]==r["base"]:
                continue
            before,after=[assess("count",r[t],r["gold"]) for t in ("base",k)]
            d["changes"]+=1
            d["gain"]+=int(after[0] and not before[0])
            d["loss"]+=int(before[0] and not after[0])
            d["lower"]+=int(before[2] and after[2] and after[3]<before[3])
        checks[k]=d
    return checks


def analyze(rows):
    data=units(rows)
    detail=[]
    model={}
    arms={}
    contrasts=[]
    for task in TASKS:
        grouped=[(uid,d) for (name,uid),d in data.items() if name==task]
        clusters=[next(iter(d.values()))["group"] for _,d in grouped]
        model[task]={}
        arm_units={}
        for k in MODELS:
            values=[]
            for (uid,d),cluster in zip(grouped,clusters,strict=True):
                val=measure(task,d,k)
                extra=outer(d,data["g5_outer",uid],k) if task=="g5_short" else {}
                values.append({**val,**extra})
                detail.append(dict(model=k,task=task,unit=uid,cluster=cluster,**val,
                    **{m:extra.get(m,"") for m in ("follow","retain","changed_outer","changed_target")}))
            model[task][k]={m:100*mean(v[m] for v in values) for m in values[0]}
            arm_units[k]=values
        arms[task]={a:{m:mean(model[task][k][m] for k in group(a)) for m in model[task]["base"]} for a in LABEL}
        for a,b in PAIRS:
            for metric in ["success"]+(["follow","single"] if task=="g5_short" else []):
                blocks=defaultdict(list)
                for i,c in enumerate(clusters):
                    def value(arm):
                        return mean(arm_units[k][i][metric] for k in group(arm))
                    blocks[c].append(value(a)-value(b))
                diff=paired(list(blocks.values()),SPEC["bootstrap_seed"],SPEC["bootstrap"])
                contrasts.append(dict(task=task,metric=metric,arm=a,reference=b,units=len(grouped),clusters=len(blocks),
                                      delta=diff[0],low=diff[1],high=diff[2]))
    logs=[read(ROOT/f"{k}_{g}.json") for g in SPEC["sizes"] for k in MODELS]
    return dict(arms=arms,per_model=model,contrasts=contrasts,retention=retention(rows),outputs=len(rows)*len(MODELS),
                seconds=round(sum(x["seconds"] for x in logs),2),peak=max(x["peak"] for x in logs)),detail


def markdown(x):
    arms=x["arms"]
    def diff(t,a="correction",b="uniform",m="success"):
        v=next(v for v in x["contrasts"] if (v["task"],v["arm"],v["reference"],v["metric"])==(t,a,b,m))
        return interval([v[k] for k in ("delta","low","high")])
    t="g5_short"
    r=arms[t]
    require(all(v["success"]==0 for v in r.values()),"Update interpretation for new panel")
    lines=["# Phase 9.10　3×3 的训练收益能迁移到更大的网格吗？","",
        f"**预设主比较**　在 40 组新 5×5 网格上，教师纠错和均匀蒸馏都没有一组能在交换目标前后两次答对。差值为 {diff(t)} 个百分点。样本中没有成功事件，重采样区间退化，不能证明两种方法等效。","",
        "## 跨尺寸和跨路径","",
        "表 1　两张图都答对的比例（%）。CountBenchQA 按单题计。最后一列为配对差值与 95% 区间（百分点）。","",
        "|任务|基座|均匀|正向空间|反向空间|教师纠错|纠错 − 均匀|","|---|---:|---:|---:|---:|---:|---:|"]
    for task,name in TASKS.items():
        lines.append("|"+name+"|"+"|".join(f"{arms[task][a]['success']:.2f}" for a in LABEL)+"|"+diff(task)+"|")
    z=arms["g5_coordinate"]["correction"]["success"]
    lines+=["",f"中心九格字形不变时，纠错组从 3×3 两步的 {arms['g3_short']['correction']['success']:.2f}% 降到 5×5 两步的 0%。给出终点行列时同一批 5×5 图达到 {z:.2f}%。提示内容和任务难度同时改变，不能把差值全部归因于路径规划。三步题还改变了终点类型。四步绕行和两步题终点相同。","",
        "每组生成 A 原图和 B 内圈目标与相邻格互换图。5×5 还生成 C 同方向外角和对角互换图。外角题用 A、C，其余网格题用 A、B。9.9 要求同一张图的两种指令顺序都对，本轮用同一句指令问两张图，两项百分比不可直接相减。","",
        "表 2　5×5 两步题的逐图行为（%）。错误跟随要求在 A、C 两次都报出当时的同方向外角数字。","",
        "|方法|A、B 单图正确|A、B 换图改答|A、C 换图改答|跟随错误外角|A、C 均正确|",
        "|---|---:|---:|---:|---:|---:|"]
    for a,v in r.items():
        lines.append("|"+LABEL[a]+"|"+"|".join(f"{v[k]:.2f}" for k in ("single","changed_target","changed_outer","follow","retain"))+"|")
    lines+=["",f"纠错组相对基座的错误外角跟随率变化为 {diff(t,'correction','base','follow')} 个百分点。互换会同时改动两个位置，外围还有重复数字，需用单格干预复核。","",
        "## 真实图片能力保留","",
        "表 3　按单次回答计分（%）。改答按原始输出文本相对基座变化统计，两个方向的变化均计入。","",
        "|任务|基座单次|均匀单次|纠错单次|纠错相对基座改答|纠错 − 基座（表 1 指标，百分点）|","|---|---:|---:|---:|---:|"]
    for task in ("nyu","coco","count"):
        v=arms[task]
        lines.append("|"+TASKS[task]+"|"+"|".join(f"{v[a]['single']:.2f}" for a in ("base","uniform","correction"))+
                     f"|{v['correction']['changed']:.2f}|{diff(task,'correction','base')}|")
    lines+=["","- NYU Depth V2 有 64 个场景。问题点名两件物体，交换提及顺序，要求直接生成较近物体英文名称。只给 RGB 图，深度用于确定答案。忽略大小写、首尾空白和末尾英文句点。它仍是两对象比较。","- COCO128 有 53 组原图和镜像。水平中心坐标在 0 到 1000 内，误差不超过 100 才算对。","- CountBenchQA 有 491 题，按整数精确匹配。上述照片曾在前序评测中出现，结果用于检查能力保留，不能当成首次接触的新基准。","",
        "## 数据和复核","",
        f"复用 Qwen3-VL-2B-Instruct 基座和四种方案各三个末步 LoRA（913、916、917）。没有重新训练或选择权重。共 {x['outputs']:,} 条贪心回答，网格最多 6 个 token，照片最多 8 个。推理批次累计 {x['seconds']/60:.1f} 分钟，PyTorch 分配显存峰值 {x['peak']:.2f} GiB。","",
        "网格用了 1,000 个 MNIST 测试集字形，与前序 10,400 个字形按像素哈希互斥。四个受干预位置的每种数字各出现四次，其他填充格受剩余字形数量限制，数字频率不均。3×3 和 5×5 的画布分别为 336 和 560 像素见方，每格均为 112 像素。","",
        "表中先按图组对训练种子取均值，再对整组样本配对重采样 5,000 次。计数按 485 个图片文件哈希成组抽样，保留题目权重。区间不包括重新训练的全部变异。只有 5×5 两步题纠错减均匀为主比较，其余仅作探索。非法输出保留在分母。","",
        "[推理协议](protocol.json) · [全部回答](predictions.csv) · [逐组计分](per_group.csv) · [配对区间](intervals.csv) · [分种子统计](summary.json)"]
    pos=lines.index("## 数据和复核")
    def total(a,m):
        return sum(x["retention"][k][m] for k in group(a))
    diag=["表 4　事后拆分。COCO 左右两列按真实坐标所在半区统计单张正确率（各 53 张）。计数列是各训练种子相对基座的累计改答次数，同一题可能计入三次。","",
          "|方法|左半区|右半区|计数改答|改小数字|错变对|对变错|","|---|---:|---:|---:|---:|---:|---:|"]
    for a in LABEL:
        rates="|".join(f"{100*total(a,m)/(53*len(group(a))):.2f}%" for m in ("left","right"))
        diag.append("|"+LABEL[a]+"|"+rates+"|"+"|".join(str(total(a,m)) for m in ("changes","lower","gain","loss"))+"|")
    diag+=["","计数改答集中在把数字改小，可能与纠正过度计数有关。当前没有专门控制计数偏差，无法将变化归因于更好的空间推理。镜像题两张都答对为零时，仍需检查左右两侧各自的表现。",""]
    lines[pos:pos]=diag
    return "\n".join(lines)+"\n"


def build():
    rows=records()
    x,detail=analyze(rows)
    fields=["id","task","group","view","prompt","gold",*MODELS]
    return {"summary.json":json.dumps(x,indent=2),"report.md":markdown(x),"per_group.csv":csv_text(detail),
            "intervals.csv":csv_text(x["contrasts"]),"predictions.csv":csv_text([{k:r[k] for k in fields} for r in rows])}


if __name__=="__main__":
    publish(ROOT,build())
