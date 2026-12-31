"""Rebuild the 9.5 shortcut study from saved text files, without GPU."""
import argparse
import json
import random
from statistics import mean
from phase95_audit import (ROOT,LAB,KEYS,ARMS,SEEDS,audit_model,read_scores,splits,gate_summary,require,read)
from phase9_report import csv_text

from phase95_audit import diagnostic

NAMES={"base":"基座","A":"原训练","B":"混合尺寸","C":"均衡终点","D":"裁剪前门控","E":"裁剪后门控","F":"中心裁剪教师"}
METRICS={"inner":"内圈两图正确","shortcut":"追随错误外角","core":"3×3 两步","detour":"内圈四步绕行",
         "far":"外角四步","direct":"直接提示内圈坐标","change_outer":"换外角改答","change_other":"换无关角改答",
         "change_inner":"换目标改答","invariant":"换外角仍正确","same":"目标交换仍原答"}


def measure(items,key):
    q=lambda mode:items["short",mode]
    def pair(task,a,b):
        return int(all(items[task,v][key]==items[task,v]["gold"] for v in (a,b)))
    ref=q("initial")[key]
    inner=pair("short","initial","inner")
    follow=int(all(q(v)[key]==q(v)["grid"][q(v)["outer"]] for v in ("initial","outer")))
    require(not (inner and follow),"Ambiguous targets")
    return dict(inner=inner,shortcut=follow,core=pair("core","core-initial","core-inner"),
                detour=pair("detour","initial","inner"),far=pair("far","initial","outer"),
                direct=pair("direct","initial","inner"),
                change_outer=int(q("outer")[key]!=ref),change_other=int(q("other")[key]!=ref),
                change_inner=int(q("inner")[key]!=ref),invariant=pair("short","initial","outer"),
                same=int(q("inner")[key]==ref),
                singles=sum(q(v)[key]==q(v)["gold"] for v in ("initial","inner")))


def bootstrap(values):
    rng=random.Random(9537)
    n=len(values)
    draws=sorted(100*sum(rng.choices(values,k=n))/n for _ in range(5000))
    return dict(pp=round(100*mean(values),2),low=round(draws[125],2),high=round(draws[4874],2))


def paired(by_key,a,b,metric):
    values=[]
    detail=[]
    for seed in SEEDS:
        left=by_key[a+"-"+seed]
        right=by_key["base" if b=="base" else b+"-"+seed]
        d=[x[metric]-y[metric] for x,y in zip(left,right,strict=True)]
        detail.append(dict(seed=seed,gained=d.count(1),lost=d.count(-1),delta=sum(d)))
        values.append(d)
    return dict(arm=a,ref=b,metric=metric,**bootstrap([sum(z)/len(SEEDS) for z in zip(*values,strict=True)]),
                counts=detail)


def analyze():
    train,records=splits()
    gates=read(ROOT/"gate.json")
    gate=gate_summary(train,gates)
    training={k:audit_model(*k.split("-"),train,gates) for k in KEYS[1:]}
    require(len(set(t["weights"] for t in training.values()))==len(training),"Repeated adapters")
    outputs={k:read_scores(k,records,training[k]["weights"] if k!="base" else "base") for k in KEYS}
    rows=[dict(**r,**{k:outputs[k][r["id"]] for k in KEYS}) for r in records]
    by_key={k:[] for k in KEYS}
    for i in range(40):
        items={(r["task"],r["var"]):r for r in rows if r["pair"]==i}
        for k in KEYS:
            by_key[k].append(measure(items,k))
    counts={k:{metric:sum(x[metric] for x in values) for metric in (*METRICS,"singles")} for k,values in by_key.items()}
    rates={}
    for arm in ARMS:
        group=[counts[k] for k in KEYS if k.split("-")[0]==arm]
        rates[arm]={metric:round(100*mean(v[metric] for v in group)/(80 if metric=="singles" else 40),2)
                    for metric in (*METRICS,"singles")}
    diffs=[paired(by_key,a,b,m) for a,b in (("D","C"),("E","C"),("F","C"),("B","A"),("C","B"),("A","base"))
           for m in ("inner","shortcut","core","far","detour")]
    changes=[dict(arm=a,seed=s,raw_changes=sum(outputs[a+"-"+s][r["id"]]!=outputs["C-"+s][r["id"]] for r in records))
             for a in ("D","E") for s in SEEDS]
    return dict(counts=counts,rates=rates,differences=diffs,changes=changes,gate=gate,training=training,
                diagnostic=diagnostic(train,records,gates)),rows,by_key


def markdown(stats):
    rates=stats["rates"]
    def pct(a,k):
        return f"{rates[a][k]:.1f}%"
    def contrast(a,b,m):
        p=next(x for x in stats["differences"] if (x["arm"],x["ref"],x["metric"])==(a,b,m))
        return f"{p['pp']:+.2f} [{p['low']:+.2f}, {p['high']:+.2f}]"
    def text(k):
        return " / ".join(str(stats["counts"][k+"-"+s]["inner"]) for s in SEEDS)
    lines=["# Phase 9.5　扩大网格后，模型会停在正确的格子吗？","",
           "[交互复查](index.html) · [逐题原始回答](predictions.csv) · [按图组计分](pairs.csv) · [统计结果](summary.json) · [训练审计](training.csv)","",
           f"**主结果**　在新图上，均衡终点 C 与裁剪前门控 D 的内圈成对正确率分别为 {pct('C','inner')} 和 {pct('D','inner')}。两者错误外角跟随率分别为 {pct('C','shortcut')} 和 {pct('D','shortcut')}。本轮没有证据表明门控提高了内圈定位能力。","",
           f"混合尺寸 B 把错误外角跟随率从 {pct('A','shortcut')} 降至 {pct('B','shortcut')}，但原 3×3 成对正确率也从 {pct('A','core')} 降至 {pct('B','core')}。不再追随错误外角，不代表能读对内圈目标。","",
           "## 1　两项主要指标","",
           "在 5×5 网格中从中心走两步，终点在内圈。每组先问原图，再分别交换目标与对格、同方向外角与对角、另一对无关外角。指令不变，六个被干预位置的数字互不相同。","",
           "- **内圈两图正确率**越高越好。原图和目标交换图都必须回答正确。单张正确率只看这两类图，每个模型共 80 张。",
           "- **错误外角跟随率**越低越好。原图和外角交换图两次都答出同方向外角的数字。单独降低此值不能证明学生学会定位，也可能只是改成猜其他格。","",
           "表 1　40 组独立底图。基座只跑一次，其余各组先分别计算每个随机种子的正确率，再取均值。","",
           "|训练条件|内圈两图都对 ↑|追随错误外角 ↓|内圈单张|3×3 两步|绕行四步到内圈|四步到外角|",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        lines.append(f"|{a} {NAMES[a]}|"+"|".join(pct(a,m) for m in ("inner","shortcut","singles","core","detour","far"))+"|")
    lines+=["","表 2　各条件的变化，单位为百分点。方括号内是对 40 组底图做 5,000 次配对重采样的 95% 区间。每次都保留同一底图的全部干预和种子。","",
            "|比较|内圈两图都对|错误外角跟随|3×3 两步|","|---|---:|---:|---:|"]
    for a,b in (("D","C"),("E","C"),("F","C"),("B","A"),("C","B"),("A","base")):
        lines.append(f"|{a} − {b}|"+"|".join(contrast(a,b,k) for k in ("inner","shortcut","core"))+"|")
    lines+=["",f"原定主比较为 D 减 C。按种子 913、916、917，C 的内圈成对答对数为 {text('C')}，D 为 {text('D')}。E 是检查 D 的梯度裁剪后追加的探索组，内圈成对答对数为 {text('E')}，不用于替换原定主比较。","",
            "区间只反映这批题目的抽样差异，未覆盖训练数据和全部模型随机性，也未校正多重比较。如果两组每道题全部同分，重采样区间退化为零，不能据此断言两种方法等效。","",
            "## 2　改答和正确是两个问题","",
            "表 3　交换后回答发生变化的比例，以及两次都读对的比例。只有交换内格才需要改答。最后一列是同一批内圈题直接告知行列后该模型的成对正确率。","",
            "|组别|换内格改答|换对应外角改答|换无关角改答|换外角仍正确|直接读行列|","|---|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        lines.append(f"|{a}|"+"|".join(pct(a,m) for m in ("change_inner","change_outer","change_other","invariant","direct"))+"|")
    lines+=["","## 3　训练设计和门控","",
            "- A 复用原有同对同序 LoRA，120 对 3×3 两步题。B 保留其中 60 对，将另外 60 对的九个字形嵌入 5×5 中心，指令保持两步。",
            "- C 保留 B 的 60 对 3×3 题和 30 对 5×5 内圈题。另 30 对改为四步到外角，原图相同，第二张改成交换对角。C 与 B 同时改变路径长度、目标位置和交换的格子，不能把差异全部归因于终点均衡。",
            "- D 和 E 使用与 C 相同的训练图、指令和更新顺序。冻结基座教师使用由方向转换的行列，学生使用方向指令。构图用数字标签，训练记录不含正确答案，优化全词表反向 KL。",
            "- 各组匹配 LoRA 初始化和 120 次 AdamW 更新。每步同一对图各生成一条回答，EOS 不计入损失。图片尺寸和教师探测开销不同，墙钟时间与算力开销不完全相同。","",
            "对冻结教师首个回答位置的全词表概率计算总变差距离 TV。目标变化量取训练图对之间的 TV。无关变化量取两张图分别交换中间行左右端点前后的平均 TV。原始权重为 0.25 + max(0, 目标变化量 − 无关变化量)，再分别在三类题内除以该类均值。只需要训练图、空间位置和教师分布。该分数衡量敏感度，无法保证教师判断正确。","",
            "表 4　教师在训练集上的视觉反应。权重按整对图片计算。","",
            "|训练题型|图对|目标变化|无关变化|权重范围|","|---|---:|---:|---:|---:|"]
    for g in stats["gate"]:
        lines.append(f"|{g['group']}|{g['pairs']}|{g['mean_target']:.3f}|{g['mean_nuisance']:.3f}|{g['minimum']:.2f}–{g['maximum']:.2f}|")
    lines+=["","### 裁剪会抵消门控吗？","",
            "D 对整对样本的梯度先乘同一个正数，再将总范数裁到 1。如果原梯度和缩放后梯度都超出阈值，理想算术下两条路径输出相同的单位方向。实际存在舍入误差，而且后续学生轨迹可能分叉。用记录的缩放后范数除以权重估计同一步的原范数。",
            "E 先裁到 1，再乘同一个归一化权重，最后交给 AdamW。这保留了输入优化器的梯度幅值变化，但有效上限随样本而变，不能把它等同于直接缩放最终参数更新。","",
            "表 5　D 和 E 对照。最后两列为相对 C 的原始回答差异数，每组 480 条，包含直接行列和各干预条件。","",
            "|种子|D 裁剪步数 / 120|D 缩放前后均达阈值 / 120|D 改答数|E 改答数|","|---|---:|---:|---:|---:|"]
    for seed in SEEDS:
        step=stats["training"]["D-"+seed]
        d,e=[x["raw_changes"] for x in stats["changes"] if x["seed"]==seed]
        lines.append(f"|{seed}|{step['clipped']}|{step['both_clipped']}|{d}|{e}|")
    info=stats["diagnostic"]
    lines+=["","## 4　更准的教师能教会学生吗？","",
            "这是看到主实验结果后追加的诊断。对同一批内圈图，冻结基座直接听行列提示，或先取中心九格后换算行列，或只看正确目标格。单格裁剪依赖已知坐标，仅用于判断数字是否可读。训练部分在训练结束后用原字形标签复核，没有把答案传给模型。","",
            "表 6　冻结基座的单张与成对结果。[原始回答](diagnostic.csv)","",
            "|输入|训练单张 / 60|训练成对 / 30|测试单张 / 80|测试成对 / 40|","|---|---:|---:|---:|---:|"]
    for view,label in (("coordinate","整图加行列"),("center","中心九格加行列"),("cell","目标格")):
        x,y=info["train_"+view],info["test_"+view]
        lines.append(f"|{label}|{x['single']}|{x['pair']}|{y['single']}|{y['pair']}|")
    lines+=["",f"训练内圈图中，整图教师两张都答对时的平均门控权重为 {info['good_weight']:.2f}，其余为 {info['bad_weight']:.2f}。这是事后关联。重测时改变了批次组成，整图坐标回答有 {info['test_coordinate']['changed']}/80 条和主评测不同，两次成绩分别保留。","",
            f"探索组 F 在 C 基础上，仅在 30 对大网格内圈题上给教师中心九格并换算行列，学生始终看未裁剪的输入。学生在原有 40 组图上的内圈两图正确率为 {pct('F','inner')}，C 为 {pct('C','inner')}。F 的测试样本参与过方法诊断，不能作为独立确认。","",
            "## 5　逐种子结果与适用范围","",
            "表 7　各指标的分母均为 40。各模型共享底图，不把三个种子视为三倍样本。","",
            "|模型|内圈两图正确|追随错误外角|3×3 两步|内圈绕行|外角四步|内圈行列直读|","|---|---:|---:|---:|---:|---:|---:|"]
    for k,r in stats["counts"].items():
        lines.append("|"+k+"|"+"|".join(str(r[m]) for m in ("inner","shortcut","core","detour","far","direct"))+"|")
    lines+=["","训练新增 960 个外围字形。测试另用 1,000 个 MNIST 字形，与所有先前记录和新增训练字形互斥。测试中心九格互异，外圈允许重复数字。5×5 内圈和外角的评测使用不同目标，四步绕行则与两步到达同一内格。评测检验既定模板下的未见手写字形，不涉及新真实照片或更大网格，也不等同于观测内部注意力。"]
    return "\n".join(lines)+"\n"


def build():
    stats,rows,by_key=analyze()
    payload=dict(names=NAMES,rates=stats["rates"],data=[dict(id=r["id"],pair=r["pair"],task=r["task"],var=r["var"],
                 moves=r["moves"],grid=r["grid"],pos=r["pos"],gold=r["gold"],outer=r["outer"],
                 outputs=[r[k] for k in KEYS]) for r in rows],keys=KEYS)
    view=(LAB/"phase95_view.html").read_text(encoding="utf-8")
    return {"report.md":markdown(stats),"summary.json":json.dumps(stats,indent=2,ensure_ascii=False)+"\n",
            "index.html":view.replace("@@DATA@@",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c")),
            "training.csv":csv_text(list(stats["training"].values())),
            "predictions.csv":csv_text([dict(r,moves=" ".join(r["moves"])) for r in rows]),
            "pairs.csv":csv_text([dict(model=k,pair=i,**r) for k,v in by_key.items() for i,r in enumerate(v)])}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    for filename,text in build().items():
        p=ROOT/filename
        if args.check:
            require(p.read_bytes()==text.encode("utf-8"),filename)
        else:
            p.write_bytes(text.encode("utf-8"))
    print("Phase 9.5 verified: 18 adapter runs, 19 x 480 answers, 40 layouts and 420 diagnostic responses")
