"""Validate matched LoRA runs, paired held-out effects and the gradient checks, no GPU."""
import json
import math
import random
import re
from statistics import mean
from phase96_report import (ROOT as P96,R,TRAIN,LAB,sha,read,panels,prior,require,decode,
                            verified,boot,interval,csv_text,publish,CORNERS)
from phase98_design import ROOT,SPEC,SEEDS,ARMS,weights

LABEL={"base":"基座","uniform":"均匀","entropy":"学生熵","vis":"原图–灰图 KL","spatial":"空间敏感度差"}
KEYS=[a+"-"+s for s in SEEDS for a in ARMS]


def audit(key,src):
    arm,seed=key.split("-")
    folder=ROOT/key
    meta=read(folder/"train.json")
    f=folder/"steps.json"
    require(meta["protocol"]==sha(ROOT/"protocol.json") and meta["key"]==key and meta["steps"]==sha(f),key)
    require(meta["initial"]==read(prior(seed)/"plan.json")["initial"]!=meta["weights"] and
            0<=meta["drift"]<=1e-6 and 0<meta["peak"] and meta["seconds"]>0,key)
    adapter=folder/"adapter.safetensors"
    if adapter.exists():
        require(sha(adapter)==meta["adapter"],key)
    log=read(f)
    order=list(range(SPEC["steps"]))
    random.Random(int(seed)).shuffle(order)
    wrange=[]
    angles=[]
    for k,(x,j) in enumerate(zip(log,order,strict=True),1):
        rows=x["rows"]
        require(x["step"]==k and x["batch"]==j and len(rows)==4 and 0<x["norm"]<math.inf,key)
        require([r["id"] for r in rows]==[r["id"] for r in src[4*j:4*j+4]],"Schedule")
        for r in rows:
            vals=[r["tv_"+v] for v in ("target","row","column","opposite")]
            require(all(0<=v<=1.00001 for v in vals) and
                    abs(r["spatial"]-vals[0]+mean(vals[1:]))<1e-5,"Spatial score")
            require("gold" not in r and 0<=r["token"]<151936 and -1e-5<=r["kl"]<math.inf and
                    0<=r["vis"]<math.inf and 0<=r["entropy"]<math.inf,"Signals")
        expected=weights([0.]*4 if arm=="uniform" else [r[arm] for r in rows])
        require([r["weight"] for r in rows]==expected and math.isclose(sum(expected),4),"Weights")
        require(math.isclose(x["loss"],mean(r["weight"]*r["kl"] for r in rows),abs_tol=1e-6,rel_tol=1e-5),"Loss")
        wrange.append(max(expected)-min(expected))
        if k==1 or k%10==0:
            c=x["direction"]
            require(-1<=c["post"]<=1 and abs(c["post"]-c["pre"])<1e-4,"Gradient angle")
            angles.append(math.degrees(math.acos(c["post"])))
        else:
            require(x["direction"] is None,"Probe schedule")
    return dict(model=key,weights=meta["weights"],steps=len(log),answers=len(log)*4,
        nonuniform=sum(w>0 for w in wrange),clipped=sum(x["norm"]>1 for x in log),
        angle=mean(angles),checks=len(angles),changed=sum(t>1. for t in angles),drift=meta["drift"],
        seconds=meta["seconds"],peak=meta["peak"])


def training():
    plan=read(ROOT/"protocol.json")
    require(plan["spec"]==SPEC and plan["train"]==sha(TRAIN/"split.json") and plan["panels"]==sha(P96/"protocol.json")
            and plan["dev"]==sha(R/"phase97-01/summary.json"),"Protocol")
    from phase9_report import verify_data_source
    verify_data_source(plan["scripts"]["phase9_data.py"])
    require(all(sha(LAB/f)==h for f,h in plan["scripts"].items() if f!="phase9_data.py"),"Script")
    src=read(TRAIN/"split.json")["train"]
    require(len(src)==240 and all("gold" not in r for r in src) and len({r["id"] for r in src})==240,"Training labels")
    results={k:audit(k,src) for k in KEYS}
    require(len({r["weights"] for r in results.values()})==len(KEYS),"Repeated weights")
    for seed in SEEDS:
        # Before the first optimizer update, student logits must match across all arms.
        initial=[]
        for a in ARMS:
            rows=read(ROOT/(a+"-"+seed)/"steps.json")[0]["rows"]
            initial.append([{k:v for k,v in r.items() if k!="weight"} for r in rows])
        require(all(x==initial[0] for x in initial),"First update mismatch")
    return results


def measure(pair):
    h,v=pair["H"],pair["V"]
    return dict(both=h["hit"]*v["hit"],h=h["hit"],v=v["hit"],
                target=(h["target"]+v["target"])/2,row=(h["row"]+v["row"])/2,
                keep=(h["retain_row"]+v["retain_row"])/2,
                robust=h["target"]*v["target"]*h["retain_row"]*v["retain_row"])


def exposure():
    # Training-only, post hoc. Use paths and model scores, never digit labels.
    routes={r["id"]:re.findall(r"cell (up|down|left|right)\b",r["route"]) for r in read(TRAIN/"split.json")["train"]}
    result=[]
    for k in KEYS:
        rows=[r for step in read(ROOT/k/"steps.json") for r in step["rows"]]
        focus=[r for r in rows if routes[r["id"]] in (["right","up"],["left","down"])]
        other=[r for r in rows if routes[r["id"]] in (["up","right"],["down","left"])]
        require(len(focus)==len(other)==60,"Order balance")
        top=[r["kl"] for r in rows if r["weight"]>1]
        low=[r["kl"] for r in rows if r["weight"]<1]
        result.append(dict(model=k,horizontal=mean(r["weight"] for r in focus),
                 vertical=mean(r["weight"] for r in other),high_kl=mean(top) if top else None,
                 low_kl=mean(low) if low else None))
    return result


def analyze():
    records=panels()["test"]
    train=training()
    data={}
    detail=[]
    for key in ["base"]+KEYS:
        w="base" if key=="base" else train[key]["weights"]
        raw=verified(ROOT,key,w)
        pairs=decode(records,raw,SPEC["test_views"])
        data[key]=[measure(p) for p in pairs]
        detail.extend(dict(model=key,id=i,pos=records[i]["places"][0],**row) for i,row in enumerate(data[key]))
    metrics=list(data["base"][0])
    means={key:{m:100*mean(x[m] for x in rows) for m in metrics} for key,rows in data.items()}
    def group(a):
        return ["base"] if a=="base" else [a+"-"+s for s in SEEDS]
    rates={a:{m:mean(means[k][m] for k in group(a)) for m in metrics} for a in LABEL}
    def paired(a,b,m):
        values=[[mean(data[k][i][m] for k in group(a))-mean(data[k][i][m] for k in group(b))
                 for i,r in enumerate(records) if r["places"][0]==pos] for pos in CORNERS]
        return boot(values,SPEC["bootstrap_seed"])
    contrasts={a+"-"+b:{m:paired(a,b,m) for m in ("both","target","row","robust")}
         for a,b in [("spatial","uniform"),("spatial","entropy"),("spatial","vis"),
                     ("vis","uniform"),("entropy","uniform"),("uniform","base")]}
    return dict(rates=rates,per_model=means,contrasts=contrasts,training=train),detail


def build():
    results,detail=analyze()
    rates,train=results["rates"],results["training"]
    delta=results["contrasts"]["spatial-uniform"]["both"]
    verdict=("区间包含零，本轮未能确认提升。" if delta[1]<=0<=delta[2] else
             "在本批题上观察到正向差异。" if delta[1]>0 else "在本批题上观察到负向差异。")
    lines=["# Phase 9.8　识别正确位置的信号能改善蒸馏吗？","",
      f"原图双序都对，均匀蒸馏 {rates['uniform']['both']:.2f}%，空间门控 {rates['spatial']['both']:.2f}%。预设主差值为空间减均匀，**{interval(delta)}** 个百分点（95% 区间）。{verdict}","",
      "表 1　最终留出的 80 张新图。三种子先各自计分再取均值，基座只跑一次。单位 %。","",
      "|方法|双序都对 ↑|水平优先|垂直优先|跟随目标 ↑|跟随同行错误角 ↓|换错角保持正确 ↑|六答全对 ↑|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    metrics=("both","h","v","target","row","keep","robust")
    for a,x in rates.items():
        lines.append("|"+LABEL[a]+"|"+"|".join(f"{x[m]:.2f}" for m in metrics)+"|")
    lines+=["","每张底图有原图、只换目标和只换同行错误角三个版本，各用两种顺序独立作答。跟随要求替换前后都输出被换位置的数字。保持正确要求换错角前后都答对。六答全对同时要求两种顺序下三个版本都正确。所有指标分母保留全部底图。","",
        "表 2　配对差值和 95% 区间，单位为百分点。第一行第一项为预设主比较。","",
        "|比较|双序都对|跟随目标|跟随同行错误角|六答全对|","|---|---:|---:|---:|---:|"]
    for name,comp in results["contrasts"].items():
        a,b=name.split("-")
        lines.append("|"+LABEL[a]+" − "+LABEL[b]+"|"+"|".join(interval(comp[m]) for m in ("both","target","row","robust"))+"|")
    lines+=["","同底图、同种子配对后平均种子，按四个终点分层，各重采样 20 张底图，共 5,000 轮。区间只覆盖本批样本的差异，未覆盖重新训练的全部不确定性。次要比较不作多重检验校正，不能事后挑最好的一组作为主结论。","",
        "表 3　每个模型的实际训练与评测。角度为加权裁剪后梯度与同一状态下未加权梯度的夹角，在第 1 步及每 10 步抽检，共 7 次。","",
        "|方法|种子|双序都对 / 80|非均匀 / 60|裁剪 / 60|平均夹角 °|训练秒|显存峰值 GiB|","|---|---|---:|---:|---:|---:|---:|---:|"]
    for k,x in train.items():
        a,s=k.split("-")
        lines.append(f"|{LABEL[a]}|{s}|{results['per_model'][k]['both']*.8:.0f}|{x['nonuniform']}|{x['clipped']}|{x['angle']:.2f}|{x['seconds']:.1f}|{x['peak']:.2f}|")
    lines+=["","训练秒数不含共享的前缀预计算、加载和评测。峰值取各轮 PyTorch 已分配显存。教师锚点重测最大对数概率偏差为 "+f"{max(x['drift'] for x in train.values()):.3g}。","",
        "## 训练与限制","",
        "Qwen3-VL-2B-Instruct，冻结视觉编码器和语言模型基座，只训练最后八层 q/v LoRA（秩 8，alpha 16）。四组每个种子共享初始化和更新次序。训练图沿用 120 对 3×3 网格，每步两对共四张，每个种子每组 60 次 AdamW 更新，学习率 0.0001，无权重衰减，梯度范数上限 1。只评最后一步。","",
        "学生只看原图和两步指令，教师关闭 LoRA，用指令换算的行列读同一张图。损失为首个回答位置的全词表反向 KL。记录当前学生贪心 token，不用正确数字训练，也无多步生成前缀。评测独立自由生成，最多 6 tokens。该实验不能证明长序列蒸馏或跨尺寸泛化。","",
        "每步对当前学生额外计算灰图及四个单角遮白分布。均匀组也做相同探测。熵、原图对灰图 KL 和空间差分别单独决定回答权重。空间差取遮白目标引起的总变差距离减三个干扰角的平均值。高分权重大，按四条回答的批内排名线性分配 0.5 至 1.5，并列取平均。权重不反传。缓存仅复用冻结前缀及教师，学生最后八层每步重算。","",
        "较大的空间差可能优先强化已经会做的样本。诊断排序能力不能直接预测优化收益，夹角改变也不保证准确率提高。本阶段与 9.3 更新次数、批大小和留出样本不同，不能跨阶段直接归因。","",
        "[训练审计](training.csv) · [按图计分](per_board.csv) · [原始回答示例](spatial-913.csv) · [统计结果](summary.json) · [训练协议](protocol.json)"]
    diag=exposure()
    lines+=["","## 追加检查　哪些指令得到更大权重？","",
          "仅用训练记录，取 9.6 预先关注的右上、左下两个终点。每个种子先水平与先垂直各 60 条回答。最后两列分别报告权重大于 1 和小于 1 的样本在对应更新前的平均反向 KL。均匀组不分高低。","",
          "表 4　按指令顺序的平均权重，以及全部路径按权重分组的 KL。各列先对种子分别统计再求均值。","",
          "|方法|先水平权重|先垂直权重|高权重组 KL|低权重组 KL|","|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        vals=[r for r in diag if r["model"].startswith(arm+"-")]
        nums=[f"{mean(r[k] for r in vals):.3f}" if vals[0][k] is not None else "—"
              for k in ("horizontal","vertical","high_kl","low_kl")]
        lines.append("|"+LABEL[arm]+"|"+"|".join(nums)+"|")
    lines+=["","[分种子记录](exposure.csv)。这是训练过程中的关联，不能据此把最终差异归因于某一个方向或权重大小。"]
    return {"report.md":"\n".join(lines)+"\n","training.csv":csv_text(list(train.values())),"exposure.csv":csv_text(diag),
            "per_board.csv":csv_text(detail),"summary.json":json.dumps(results,indent=2)}


if __name__=="__main__":
    publish(ROOT,build())
