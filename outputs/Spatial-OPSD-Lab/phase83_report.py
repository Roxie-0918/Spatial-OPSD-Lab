"""Audit KL objectives and evaluate with the frozen Phase 6.8 question metadata."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean

from phase66_report import jsonl, score
from phase81 import SOURCE, check, csv_rows, read, EPS

LABEL = {"base":"基座","ordinary":"反向 KL","forward":"正向 KL","mixed":"混合 KL"}
NEW = ("forward","mixed")


def audit(out):
    ref = read(SOURCE/"ordinary/config.json")
    ver = read(out/"eval/verified.json")
    check(ver["dev_sha256"] == read(SOURCE/"eval/verified.json")["dev_sha256"],"Development set changed")
    schedule = read(out/"schedule.json")
    check(schedule == read(SOURCE/"schedule.json") and len(schedule)==128 and len(set(schedule))==24,
          "Schedule changed")
    old = read(SOURCE/"ordinary/rollouts.json")
    training = {}
    for a in NEW:
        d = out/a
        cfg = read(d/"config.json")
        info = read(d/"summary.json")
        check(cfg["method"]==a and cfg["reverse_fraction"]==(.5 if a=="mixed" else 0), "Objective changed")
        for k in ref.keys() - {"objective","method","gpu","trainer_sha256","script_sha256"}:
            check(cfg[k]==ref[k],k)
        check(info["reload_checked"] and info["teacher_anchor_drift"]<=1e-6 and
              cfg["initial_sha256"]!=info["final_sha256"]==ver["weights"][a], "Checkpoint changed")
        steps = read(d/"steps.json")
        roll = read(d/"rollouts.json")
        check(len(steps)==info["steps"]==32 and len(roll)==info["rollouts"]==256,"Incomplete log")
        for i,r in enumerate(roll):
            check((r["id"],r["step"],r["order"]) == (schedule[i//2],i//8+1,("orig","swap")[i%2]),
                  "Rollout order")
            if i<8:
                check(r["response_ids"]==old[i]["response_ids"] and
                      math.isclose(r["mean_reverse"],old[i]["mean_token_kl"],abs_tol=1e-6),"First batch")
            target = (r["mean_reverse"]+r["mean_forward"])/2 if a=="mixed" else r["mean_forward"]
            check(math.isclose(target,r["mean_token_kl"],abs_tol=1e-6),"KL direction")
        for i,s in enumerate(steps):
            batch = roll[8*i:8*i+8]
            count = sum(len(r["response_ids"]) for r in batch)
            loss = sum(len(r["response_ids"])*r["mean_token_kl"] for r in batch)/count
            check(s["step"]==i+1 and count==s["tokens"] and math.isclose(loss,s["loss"],abs_tol=1e-6),
                  "Loss mismatch")
        training[a] = info
    return training, set(schedule)


def evaluate(out, pool):
    prior = csv_rows(SOURCE/"scores.csv")
    key = lambda r:(r["id"],r["order"])
    data = {a:{key(r):r for r in prior if r["arm"]==a} for a in ("base","ordinary")}
    base = data["base"]
    check(len(base)==320 and base.keys()==data["ordinary"].keys(),"Reference records")
    for a in NEW:
        data[a] = {}
        for raw in jsonl(out/f"eval/{a}.jsonl"):
            k = key(raw)
            b = base[raw["id"],"orig"]
            check(k not in data[a] and raw["arm"]==a and b["split"]==raw["split"],"Duplicate or wrong split")
            meta = dict(options=[dict(name=b[t]) for t in "AB"],answer="A" if b["A"]==b["gold"] else "B")
            r = score(dict(raw,epoch=1),meta)
            check(r["gold"]==base[k]["gold"] and r["A"]==base[k]["A"] and
                  abs(r["teacher_p_gold"]-float(base[k]["teacher_p_gold"]))<1e-10,"Changed teacher")
            data[a][k] = r
        check(data[a].keys()==base.keys(),"Missing scores")
    rows = []
    for k,b in sorted(base.items()):
        r = {t:b[t] for t in ("split","id","order","A","B","gold")}
        r.update(selected=int(b["id"] in pool),teacher_p_gold=float(b["teacher_p_gold"]))
        for a in LABEL:
            x = data[a][k]
            for field in ("text","predicted","correct","p_gold","tie","kl","gray_p_gold"):
                typ = str if field in ("text","predicted") else int if field in ("correct","tie") else float
                r[a+"_"+field] = typ(x[field])
        rows.append(r)
    return rows


def stats(rows,a):
    pairs = {(r["id"],r["order"]):r[a+"_correct"] for r in rows}
    ids = {k for k,o in pairs}
    errors = [r for r in rows if not r["base_correct"]]
    ds = [r[a+"_p_gold"]-r["base_p_gold"] for r in errors]
    return dict(n=len(ids),both=sum(pairs[k,"orig"]*pairs[k,"swap"] for k in ids),
                correct=sum(pairs.values()),fixed=sum(r[a+"_correct"] for r in errors),
                lost=sum(not r[a+"_correct"] and r["base_correct"] for r in rows),
                changed=sum(r[a+"_predicted"]!=r["base_predicted"] for r in rows),
                invalid=sum(not r[a+"_predicted"] for r in rows),ties=sum(r[a+"_tie"] for r in rows),
                errors=len(errors),up=sum(d>EPS for d in ds),down=sum(d < -EPS for d in ds),
                delta_pp=100*mean(ds),kl=mean(r[a+"_kl"] for r in rows))


def report(summary,rows):
    lines = ["# Phase 8.3　改用正向或混合 KL，学生能否纠错？","",
             "[逐题分数](scores.csv) · [汇总](summary.json) · [训练代码](../../phase83_train.py)","",
             "主指标是开发集同一场景两个排列都答对的数量。改对和改错按完整生成的每个排列计数，相对基座计算。"
             "概率变化只统计基座答错的排列，是正确项在 A/B 间的归一化概率变化。所有组统一用首位置反向 KL 评估分布差异。","",
             "| 数据 | 方法 | 双序都对 | 答对排列 | 改对 / 改错 | 原错题平均变化（百分点） | 平局 | 平均 KL |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for group,name in (("dev","开发集"),("selected","入选训练场景"),("train","全训练集")):
        for a,label in LABEL.items():
            s = summary[group][a]
            lines.append(f'| {name} | {label} | {s["both"]}/{s["n"]} | {s["correct"]}/{2*s["n"]} | '
                         f'{s["fixed"]} / {s["lost"]} | {s["delta_pp"]:+.3f} | {s["ties"]} | {s["kl"]:.6f} |')
    lines += ["","## 开发集对单个场景有多敏感？","",
              "每次去掉一个有错答的场景及其所有排列，再计算其余原错题的正确项概率平均变化。单位为百分点。只重算统计值，未重新训练。","",
              "| 去掉的场景 | 反向 KL | 正向 KL | 混合 KL |","|---|---:|---:|---:|"]
    for sid, drops in summary["omit_scene"].items():
        lines.append(f"| {sid} | " + " | ".join(f"{d:+.3f}" for d in drops.values())+" |")
    lines += ["","如果去掉一个场景就使平均变化从正转负，说明结果对样本构成敏感。这不是置信区间。",
              "","## 原先答错的排列","","单元格为正确物体概率。† 表示完整生成答对，平局单独核对生成结果。","",
              "| 范围 | 场景 | 排列 | 正确物体 | 教师 | 基座 | 反向 KL | 正向 KL | 混合 KL |",
              "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["base_correct"] or (r["split"]=="train" and not r["selected"]):
            continue
        group = "开发" if r["split"]=="dev" else "训练"
        order = "原题" if r["order"]=="orig" else "换序"
        cells = [f'{r[a+"_p_gold"]:.2%}'+("†" if r[a+"_correct"] else "") for a in LABEL]
        lines.append(f'| {group} | {r["id"]} | {order} | {r["gold"]} | {r["teacher_p_gold"]:.2%} | '
                     +" | ".join(cells)+" |")
    lines += ["","## 控制条件与限制","",
        "- 复用 Phase 6.8 基座及普通累加组的反向 KL 结果。本轮新训练正向 KL 和混合 KL，均不做 PCGrad。"
        "使用相同的初始化、种子 42、24 个场景及出现顺序、学习率 3e-5、32 步。检查首批 8 条生成和反向 KL 一致。之后各组由自己的学生生成回答。",
        "- 学生只看 RGB，教师额外读取深度。反向为 KL(学生‖教师)，正向为 KL(教师‖学生)，混合取二者算术平均。"
        "训练使用学生生成前缀上的全词表分布，按有效回答 token 数平均，不计 EOS。训练过程不读答案，事后才按标签统计。",
        "- 只有单个种子，开发集已反复使用。入选训练场景包含在全训练集内。本轮未用 NYU 留出集或 BLINK 选模型，不能据此推出泛化提升。"]
    return "\n".join(lines)+"\n"


def generate(out):
    training,pool = audit(out)
    rows = evaluate(out,pool)
    summary = {"training":training}
    errors = [r for r in rows if r["split"]=="dev" and not r["base_correct"]]
    summary["omit_scene"] = {
        sid: {a:100*mean(r[a+"_p_gold"]-r["base_p_gold"] for r in errors if r["id"]!=sid)
              for a in ("ordinary",*NEW)} for sid in sorted({r["id"] for r in errors})}
    for group in ("dev","train","selected"):
        sub = [r for r in rows if (r["selected"] if group=="selected" else r["split"]==group)]
        summary[group] = {a:stats(sub,a) for a in LABEL}
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return {"summary.json":json.dumps(summary,indent=2,allow_nan=False)+"\n",
            "scores.csv":"\ufeff"+buf.getvalue(),"report.md":report(summary,rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    for name, text in generate(args.out).items():
        path = args.out/name
        if args.check:
            check(path.read_text(encoding="utf-8")==text,"Mismatch: "+name)
        else:
            path.write_bytes(text.encode("utf-8"))
    print("Phase 8.3 audit passed")
