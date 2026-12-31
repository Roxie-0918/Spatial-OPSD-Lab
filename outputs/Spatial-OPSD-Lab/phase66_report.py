"""Label-based scoring after the complete training and inference run."""
import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean, median

from phase64_report import DATA, decode, read
from phase65_report import ORDERS, sha

EPOCHS=(0,1,3,5)
SPLITS={"train":"训练集","dev":"开发集"}


def jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def check_updates(out):
    cfg=read(out/"config.json")
    options={r["id"]:[o["name"] for o in r["options"]] for r in read(DATA/"manifest.json")["examples"] if r["split"]=="train"}
    if cfg["train_sha256"]!=sha(DATA/"train.jsonl"):
        raise ValueError("Training data changed")
    ids=[Path(r["images"][0]).stem for r in jsonl(DATA/"train.jsonl")]
    if len(ids)!=128 or len(set(ids))!=128:
        raise ValueError("Training coverage")
    current=cfg["initial_sha256"]
    result=[]
    for epoch in range(1,6):
        folder=out/f"epoch{epoch}"
        info=read(folder/"summary.json")
        logs=read(folder/"steps.json")
        rows=read(folder/"rollouts.json")
        if not (info["initial_sha256"]==current!=info["final_sha256"] and
                info["epoch"]==epoch and info["steps"]==len(logs)==32 and
                info["updates"]==epoch*32 and info["teacher_anchor_drift"]<=1e-6 and
                info["reload_checked"] and (folder/"optimizer.pt").stat().st_size>0 and
                (folder/"adapter.safetensors").stat().st_size>0):
            raise ValueError(f"Invalid checkpoint at epoch {epoch}")
        current=info["final_sha256"]
        perm=ids.copy()
        random.Random(cfg["seed"]+epoch-1).shuffle(perm)
        expected=[(i//4+1,sid,o) for i,sid in enumerate(perm) for o in ORDERS]
        if [(r["step"],r["id"],r["order"]) for r in rows]!=expected:
            raise ValueError("Order pairing or training coverage mismatch")
        total=0
        for step,log in enumerate(logs,1):
            batch=rows[(step-1)*8:step*8]
            count=sum(len(r["response_ids"]) for r in batch)
            total+=count
            loss=sum(len(r["response_ids"])*r["mean_token_kl"] for r in batch)/count
            if (count!=log["tokens"] or log["step"]!=step or not math.isfinite(log["grad_norm"])
                    or not math.isclose(log["loss"],loss,abs_tol=1e-6)):
                raise ValueError("Invalid token weighting")
        if total!=info["tokens"] or len(rows)!=info["rollouts"]:
            raise ValueError("Invalid token count")
        answers={}
        for r in rows:
            sid,order=r["id"],r["order"]
            opts=options[sid] if order=="orig" else options[sid][::-1]
            answers[sid,order]=(decode(r,opts,"letter")[0],r["text"])
        if epoch==1:
            first_answers=answers
        info["text_changed"]=sum(v[1]!=first_answers[k][1] for k,v in answers.items())
        info["object_changed"]=sum(v[0]!=first_answers[k][0] for k,v in answers.items())
        if epoch==1:
            prior=read(DATA.parent/"phase65-01/letter/rollouts.json")
            if [(r["step"],r["id"],r["order"]) for r in prior]!=expected:
                raise ValueError("Prior run order differs")
            info.update(prior_diff_text=sum(a["text"]!=b["text"] for a,b in zip(rows,prior)),
                        prior_diff_first=sum(a["response_ids"][0]!=b["response_ids"][0] for a,b in zip(rows,prior)))
        info.update(online_first=mean(r["first_kl"] for r in rows),
                    online_kl=sum(r["loss"]*r["tokens"] for r in logs)/total,
                    clipped=sum(r["grad_norm"]>1 for r in logs))
        result.append(info)
    return result


def score(raw,meta):
    opts=[x["name"] for x in meta["options"]]
    gold=opts["AB".index(meta["answer"])]
    if raw["order"]=="swap":
        opts.reverse()
    obj,strict=decode(raw,opts,"letter")
    rgb,gray,teacher=[raw[k] for k in ("rgb","gray","teacher")]
    for part in (rgb,gray,teacher):
        if not 0<=part["pa"]<=1 or not 0<part["mass"]<=1.0000001 or part["choice"] not in "AB":
            raise ValueError("Invalid candidate probabilities")
    if not math.isfinite(raw["kl"]) or raw["kl"]< -1e-9:
        raise ValueError("Invalid KL")
    select=lambda p:opts["AB".index(p["choice"])]
    prob=lambda p:p["pa"] if gold==opts[0] else 1-p["pa"]
    return dict(epoch=raw["epoch"],split=raw["split"],id=raw["id"],order=raw["order"],
                gold=gold,A=opts[0],B=opts[1],text=raw["text"],predicted=obj,strict=int(strict),
                correct=int(obj==gold),rgb_forced=select(rgb),gray_forced=select(gray),
                teacher_forced=select(teacher),tie=int(rgb["tie"]),gray_tie=int(gray["tie"]),
                p_gold=prob(rgb),gray_p_gold=prob(gray),teacher_p_gold=prob(teacher),
                gray_correct=int(select(gray)==gold),flip=int(select(gray)!=select(rgb)),
                abs_vis=abs(rgb["pa"]-gray["pa"]),signed_vis=prob(rgb)-prob(gray),
                kl=raw["kl"],ab_mass=rgb["mass"])


def summarize(rows,base):
    if rows.keys()!=base.keys() or not rows:
        raise ValueError("Expected matching evaluation samples")
    ids=sorted({k[0] for k in rows})
    if rows.keys()!={(sid,o) for sid in ids for o in ORDERS}:
        raise ValueError("Missing order")
    def both(records):
        return {sid for sid in ids if all(records[sid,o]["correct"] for o in ORDERS)}
    now,old=both(rows),both(base)
    def avg(k):
        return mean(r[k] for r in rows.values())
    def count(k):
        return sum(r[k] for r in rows.values())
    consistent=sum(bool(rows[s,"orig"]["predicted"]) and
                   rows[s,"orig"]["predicted"]==rows[s,"swap"]["predicted"] for s in ids)
    per_scene={sid:mean(rows[sid,o]["kl"]-base[sid,o]["kl"] for o in ORDERS) for sid in ids}
    omit=[(sum(per_scene.values())-d)/(len(ids)-1) for d in per_scene.values()] if len(ids)>1 else [0.]
    return dict(n=len(ids),both=len(now),consistent=consistent,correct=count("correct"),strict=count("strict"),
                invalid=sum(not r["predicted"] for r in rows.values()),gained=sorted(now-old),lost=sorted(old-now),
                orig=sum(rows[sid,"orig"]["correct"] for sid in ids),
                swap=sum(rows[sid,"swap"]["correct"] for sid in ids),
                changed=sum(rows[k]["predicted"]!=base[k]["predicted"] for k in rows),
                ties=count("tie"),gray_ties=count("gray_tie"),gray_correct=count("gray_correct"),
                gray_flip=count("flip"),abs_vis=avg("abs_vis"),signed_vis=avg("signed_vis"),
                mean_kl=avg("kl"),median_kl=median(r["kl"] for r in rows.values()),
                p_gold=avg("p_gold"),gray_p_gold=avg("gray_p_gold"),
                kl_omit_range=[min(omit),max(omit)],min_ab_mass=min(r["ab_mass"] for r in rows.values()))


def collect(out,train):
    ver=read(out/"eval/verified.json")
    if ver["dev_sha256"]!=sha(DATA/"dev.jsonl"):
        raise ValueError("Development data changed")
    meta=read(DATA/"manifest.json")["examples"]
    if len({m["scene"] for m in meta})!=160 or len({m["id"] for m in meta})!=160:
        raise ValueError("Scene overlap")
    meta={m["id"]:m for m in meta}
    index={split:{sid for sid,r in meta.items() if r["split"]==split} for split in SPLITS}
    if len(index["train"])!=128 or len(index["dev"])!=32:
        raise ValueError("Unexpected dataset size")
    allrows={s:{} for s in SPLITS}
    stats={s:{} for s in SPLITS}
    for epoch in EPOCHS:
        expected=train[epoch-1]["final_sha256"] if epoch else train[0]["initial_sha256"]
        if ver["epochs"][str(epoch)]!=expected:
            raise ValueError("Checkpoint mismatch")
        raw=jsonl(out/f"eval/epoch{epoch}.jsonl")
        if len(raw)!=320 or any(r["epoch"]!=epoch or r["id"] not in index[r["split"]] for r in raw):
            raise ValueError("Invalid split")
        for split in SPLITS:
            rows={(r["id"],r["order"]):score(r,meta[r["id"]]) for r in raw if r["split"]==split}
            if {k[0] for k in rows}!=index[split]:
                raise ValueError("Missing scenes")
            allrows[split][epoch]=rows
            stats[split][epoch]=summarize(rows,allrows[split][0])
    return stats,allrows


def render(out,train,stats,allrows):
    lines=["# Phase 6.6 · 多轮蒸馏是否改变了空间判断？","",
           "用 Qwen3-VL-2B-Instruct 连续训练五轮。原图上用完整生成评分，每张图分别以原顺序和换序提问。只有两次都选对同一物体，才计入「双序都对」。","",
           "[逐题对比](index.html) · [全部评估记录](scores.csv) · [统计数据](summary.json)","",
           "## 固定权重评估","",
           "| 数据 | 轮次 | 原顺序 | 换序 | 双序都对 | 新增 / 失去 | 选同一物体 | 首位置平均 KL |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split,name in SPLITS.items():
        for e,r in stats[split].items():
            n=r["n"]
            lines.append(f"| {name} | {e} | {r['orig']}/{n} | {r['swap']}/{n} | {r['both']}/{n} | {len(r['gained'])} / {len(r['lost'])} | {r['consistent']}/{n} | {r['mean_kl']:.6f} |")
    lines+=["","轮次 0 为基座。新增和失去均相对基座按场景配对计算。「选同一物体」也包含两次都选错。KL 为完整词表上的 KL(学生 ‖ 教师)，只在首个回答位置计算，不使用正确答案。","",
            "### 开发集逐题变化","",
            "| 轮次 | 新增双序都对 | 失去双序都对 | 物体改变次数 | 每次排除一个场景后的平均 KL 差值范围 |",
            "|---|---|---|---:|---:|"]
    for e in EPOCHS[1:]:
        r=stats["dev"][e]
        lo,hi=r["kl_omit_range"]
        lines.append(f"| {e} | {', '.join(r['gained']) or '无'} | {', '.join(r['lost']) or '无'} | {r['changed']}/64 | {lo:+.6f} 至 {hi:+.6f} |")
    lines+=["","差值为当前轮次减去训练前，负值表示平均分布更接近教师。排除一图时同时移除其两个排列，只用于敏感性分析。正式得分保留全部场景。","",
            "## 开发集基座错题 · 教师能提供多少纠错信号？","",
            "下表只跟踪基座原本答错的排列，列出正确物体在 A/B 内的归一化概率。教师多看了深度数值。教师概率超过 50% 表示该排列上偏向正确物体。","",
            "| 场景 | 顺序 | 正确物体 | 基座 | 第 1 轮 | 第 3 轮 | 第 5 轮 | 冻结教师 |",
            "|---|---|---|---:|---:|---:|---:|---:|"]
    errors=[(k,r) for k,r in allrows["dev"][0].items() if not r["correct"]]
    for key,r in errors:
        sid,order=key
        label="原题" if order=="orig" else "换序"
        vals=[allrows["dev"][e][key]["p_gold"] for e in EPOCHS]+[r["teacher_p_gold"]]
        lines.append(f"| [{sid}](../nyu-128/images/{sid}.png) | {label} | {r['gold']} | "+" | ".join(f"{x:.2%}" for x in vals)+" |")
    count=sum(r["teacher_p_gold"]>.5 for _,r in errors)
    lines+=["",f"基座答错的 {len(errors)} 次中，教师有 {count} 次偏向正确物体。这是对开发集错误的事后诊断，训练时没有用这些答案来筛选样本。","",
            "## 灰图对照","",
            "灰图保持尺寸、问题和选项不变，像素统一为 RGB(128,128,128)。只比较 A/B 内归一化概率。灰图强制选择与原图答案的吻合率可以反映文字线索或猜测，不能作为灰图上的视觉能力。","",
            "| 数据 | 轮次 | 灰图吻合 | 原图换灰图后改选 | 平均绝对概率差 | 原图正确选项平均概率增量 | 原图 / 灰图平局数 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for split,name in SPLITS.items():
        for e,r in stats[split].items():
            n=2*r["n"]
            lines.append(f"| {name} | {e} | {r['gray_correct']}/{n} | {r['gray_flip']}/{n} | {100*r['abs_vis']:.2f} pp | {100*r['signed_vis']:+.2f} pp | {r['ties']} / {r['gray_ties']} |")
    lines+=["","pp 表示百分点。平均绝对差衡量去掉画面后概率改变多少。有符号增量计算 P(正确选项 | 原图) − P(正确选项 | 灰图)。强制选择平局取 A。灰图干预同时改变了画面分布，单凭差值无法证明空间推理能力提高。","",
            "## 训练过程","",
            "| 轮次 | 累计更新 | 回答 token 数 | 首位置 KL | 全回答 KL | 梯度裁剪次数 | 教师锚点变化 | 显存峰值 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in train:
        e=r["epoch"]
        lines.append(f"| [{e}](epoch{e}/adapter.safetensors) | {r['updates']} | {r['tokens']} | {r['online_first']:.6f} | {r['online_kl']:.6f} | {r['clipped']} | {r['teacher_anchor_drift']:.2g} | {r['peak_gib']:.2f} GiB |")
    a=train[0]
    lines+=["","| 训练轮次 | 相对第一轮文本变化 | 相对第一轮物体变化 |","|---|---:|---:|"]
    for r in train:
        lines.append(f"| {r['epoch']} | {r['text_changed']}/256 | {r['object_changed']}/256 |")
    match="相同" if a["same_as_phase65"] else "不同"
    lines+=["","训练中每批都使用当时的学生生成回答。首位置取 256 次回答的均值，全回答按全部非 EOS token 加权。不同批次使用的学生参数不同，请与上方固定权重结果区分。","",
            "## 实验边界与复核","",
            "- 128 个训练场景、32 个开发场景，按场景隔离。学生只看图片和问题，冻结教师额外看深度，换序时深度说明同步换序。评分时才读取正确答案。没有使用留出集或 BLINK。",
            "- 同一初始基座，末四层 q/v LoRA，秩 8，alpha 16。每步 4 张图，每图两种顺序。学习率 3e-5，AdamW 状态跨轮保留，梯度裁剪 1。每轮按种子 42 至 46 重新打乱，贪心生成最多 12 个 token。",
            f"- Phase 6.5 未保存优化器状态，本次重跑第一轮。与上次同序的 256 条回答相比，首 token 不同 {a['prior_diff_first']} 条，完整文本不同 {a['prior_diff_text']} 条，最终权重指纹{match}。轮次比较均来自本次连续训练。",
            "- 只有一个训练种子。开发集参与过程诊断，小差异不足以确定最优轮次或证明泛化提升。"]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def write(out):
    train=check_updates(out)
    stats,allrows=collect(out,train)
    info=dict(train=train,scores=stats)
    (out/"summary.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    with (out/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(allrows["dev"][0].values()))))
        writer.writeheader()
        for split in SPLITS:
            for k in sorted(allrows[split][0]):
                for e in EPOCHS:
                    writer.writerow(allrows[split][e][k])
    render(out,train,stats,allrows)
    data={s:{sid:[[rr[e][sid,o] for o in ORDERS] for e in EPOCHS] for sid,o in rr[0] if o=="orig"}
          for s,rr in allrows.items()}
    template=Path(__file__).with_name("phase66_view.html").read_text(encoding="utf-8")
    payload=json.dumps(dict(stats=stats,scenes=data,epochs=EPOCHS),allow_nan=False,ensure_ascii=False)
    (out/"index.html").write_text(template.replace("__PAYLOAD__",payload.replace("<","\\u003c")),encoding="utf-8")
    print(out/"report.md")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    write(parser.parse_args().out.resolve())
