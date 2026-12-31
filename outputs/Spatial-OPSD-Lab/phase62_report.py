"""Build a paired comparison. Keep replicated BLINK orders separate."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

NAMES={"base":"冻结基座","uniform":"普通 OPSD","kl":"KL 门控","depth":"深度门控"}
GROUPS={"dev":"NYU 开发","nyu":"NYU 留出","blink":"BLINK 原顺序","blink_ba":"BLINK B 在前","both":"BLINK 两次都对"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(root):
    rows={}
    for model in NAMES:
        with (root/(model+"-eval.csv")).open(encoding="utf-8-sig",newline="") as f:
            data=list(csv.DictReader(f))
        rows[model]={}
        for group,n in (("dev",32),("nyu",16),("blink",124),("blink_ba",124)):
            subset={r["id"]:r for r in data if r["group"]==group}
            if len(subset)!=n or len(data)!=296:
                raise ValueError("Incomplete evaluation: "+model)
            for k,r in subset.items():
                if r["gold"] not in ("A","B") or r["choice"] not in ("A","B",""):
                    raise ValueError("Unexpected option")
                if model!="base" and rows["base"][group][k]["gold"]!=r["gold"]:
                    raise ValueError("Answer mismatch")
                if not math.isfinite(float(r["ab_nll"])):
                    raise ValueError("Nonfinite NLL")
            rows[model][group]=subset
    return rows


def summarize(rows):
    scores={}
    correct={}
    for model,groups in rows.items():
        correct[model]={g:{k for k,r in records.items() if r["choice"]==r["gold"]}
                        for g,records in groups.items()}
        correct[model]["both"]=correct[model]["blink"]&correct[model]["blink_ba"]
    for model,groups in rows.items():
        scores[model]={}
        for group in GROUPS:
            n=124 if group=="both" else len(groups[group])
            good=correct[model][group]
            s=dict(n=n,correct=len(good),accuracy=len(good)/n)
            for baseline in ("base","uniform"):
                ref=correct[baseline][group]
                s["vs_"+baseline]=dict(fixed=sorted(good-ref),hurt=sorted(ref-good))
            if group!="both":
                records=list(groups[group].values())
                s.update(chosen_a=sum(r["choice"]=="A" for r in records),
                         unparsed=sum(not r["choice"] for r in records),
                         nll=statistics.mean(float(r["ab_nll"]) for r in records),
                         nonletter_first=sum(int(r["first"]) not in (32,33) for r in records))
            scores[model][group]=s
    return scores


def report(root):
    rows=load_rows(root)
    stats=summarize(rows)
    audit=read(root/"audit.json")
    summaries={p:read(root/p/"summary.json") for p in ("uniform","kl","depth")}
    changes=[]
    for g,examples in rows["base"].items():
        for k,r in examples.items():
            choices={m:rows[m][g][k]["choice"] for m in NAMES}
            if len(set(choices.values()))>1:
                changes.append(dict(group=g,id=k,gold=r["gold"],**choices))
    with (root/"changed.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["group","id","gold",*NAMES])
        w.writeheader()
        w.writerows(changes)
    (root/"scores.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    lines=["# Phase 6.2 · 首个回答 token 加权对照","",
           "比较冻结基座、均匀蒸馏和两种静态加权。所有评估都只使用原图和问题。BLINK 两种排列是同一批图，两次都答对是交集。开发集参与过设计，留出集与 BLINK 也曾用于报告历史基线。","",
           "| 评估 | 冻结基座 | 普通 OPSD | KL 门控 | 深度门控 |","|---|---:|---:|---:|---:|"]
    for g,title in GROUPS.items():
        vals=[stats[m][g] for m in NAMES]
        lines.append("| "+title+" | "+" | ".join(f"{v['correct']}/{v['n']}（{v['accuracy']:.2%}）" for v in vals)+" |")
    lines+=["","## 与普通 OPSD 比较","",
            "| 评估 | KL 改对 | KL 改错 | 深度改对 | 深度改错 |","|---|---:|---:|---:|---:|"]
    for g,title in GROUPS.items():
        vals=[str(len(stats[m][g]["vs_uniform"][field])) for m in ("kl","depth") for field in ("fixed","hurt")]
        lines.append("| "+title+" | "+" | ".join(vals)+" |")
    lines+=["","## 出现选择变化的题","",
            "| 集合 | 题号 | 正解 | 基座 | 普通 | KL | 深度 |","|---|---|---|---|---|---|---|"]
    for r in changes:
        g,k=r["group"],r["id"]
        data={"dev":"nyu-128","nyu":"nyu-pilot","blink":"blink-depth-val","blink_ba":"blink-depth-ba"}[g]
        suffix="jpg" if g.startswith("blink") else "png"
        lines.append(f"| {GROUPS[g]} | [{k}](../{data}/images/{k}.{suffix}) | {r['gold']} | "+" | ".join(r[m] or "未解析" for m in NAMES)+" |")
    if not changes:
        lines.append("| 全部条件 | 无变化 | — | — | — | — | — |")
    lines+=["","## 选项概率与输出格式","",
            "| 集合 | 模型 | 选 A | 未解析 | 首 token 非 A/B | 首位置 A/B 平均负对数似然 |","|---|---|---:|---:|---:|---:|"]
    for g,title in GROUPS.items():
        if g=="both":
            continue
        for m,label in NAMES.items():
            r=stats[m][g]
            lines.append(f"| {title} | {label} | {r['chosen_a']} | {r['unparsed']} | {r['nonletter_first']} | {r['nll']:.5f} |")
    lines+=["","主指标按贪心生成后解析出的字母计算，未解析计错。负对数似然仅对首位置的 A、B 两个字母归一化，越低越好。若回答以左括号等开头，该值只供诊断，不能当作生成选项的完整概率。","",
            "## 训练与复核","",
            "- Qwen3-VL-2B-Instruct，共用冻结基座。教师额外看深度测量，学生只看 RGB 和问题。LoRA 仅挂在末四层 q/v，rank 8，alpha 16。AdamW 学习率 3e-5，种子 42，单轮 128 图，每 8 图更新一次。",
            "- 全部模型使用相同初始化、训练顺序、批次。每个学生自行贪心生成，教师沿该学生的回答前缀评分。损失为逐位置全词表反向 KL 乘权重后求和，再除以本批总权重。权重不参与求导。",
            f"- 根据 Phase 6.1 的冻结分数，KL 组选首位置 KL 最大的 25 题，深度组选真深度相对于交换深度对教师原选项的概率支持至少高 10 个百分点的 25 题，两组重叠 {audit['overlap']} 题。入选题首位置原始权重为 4，其他位置为 1。未按正确答案分配权重，没有在训练中重新排序。",
            "- 各组目标加权不同，不直接比较训练日志中的加权损失。基座使用历史逐题记录，并在每个评估条件抽查第一题的原文和首位置分数。各训练组都重新加载最终权重评估。这是单种子小样本实验。",
            "","| 训练组 | 更新次数 | 回答 token | 峰值张量显存 | 权重 |","|---|---:|---:|---:|---|"]
    for m,s in summaries.items():
        lines.append(f"| {NAMES[m]} | {s['steps']} | {s['tokens']} | {s['peak_allocated_gib']:.2f} GiB | [适配器]({m}/adapter.safetensors) |")
    lines+=["","[逐题变化](changed.csv) · [完整统计](scores.json) · [训练核对](audit.json) · "+
            " · ".join(f"[{title}预测]({m}-eval.csv)" for m,title in NAMES.items()),""]
    if (root/"replay.json").exists():
        replay=read(root/"replay.json")
        lines+=["## 固定同一批回答后的 KL","",
                "三组最终权重都沿普通 OPSD 记录的学生回答前缀重新打分。各位置等权，使用完整词表。下表数值越小表示在该批回答上越接近教师。训练样本内的差异不能代替外部评估。","",
                "| 比较范围 | 基座 | 普通 OPSD | KL 门控 | 深度门控 |","|---|---:|---:|---:|---:|"]
        for group,title,metric in [("all","全部回答 token","token_mean"),("all","全部场景首位置","first_mean"),
                                    ("kl","KL 组选中题首位置","first_mean"),("depth","深度组选中题首位置","first_mean")]:
            s=replay[group]
            count=s["tokens"] if metric=="token_mean" else s["images"]
            lines.append("| "+title+f"（{count}） | "+" | ".join(f"{s[m][metric]:.6f}" for m in NAMES)+" |")
        s=replay["all"]
        later=s["tokens"]-s["images"]
        if later:
            suffix=[(s[m]["token_mean"]*s["tokens"]-s[m]["first_mean"]*s["images"])/later for m in NAMES]
            lines.append(f"| 首位置之后（{later}） | "+" | ".join(f"{v:.6f}" for v in suffix)+" |")
        lines+=["","[逐题回放](replay.csv) · [回放汇总](replay.json)",""]
    lines+=["## 答案未变时的分数变化","",
            "与普通 OPSD 相比，在首个位置比较正确字母相对另一字母的对数概率差。仅保留两边首 token 都是 A/B 的行，防止把输出括号等格式差异计成字母判断。按变化是否超过 0.000001 nat 分组。","",
            "| 集合 | 门控 | 分差增大 | 分差减小 | 基本不变 | 未纳入 |","|---|---|---:|---:|---:|---:|"]
    details=[]
    for group in ("dev","nyu","blink","blink_ba"):
        for m in ("kl","depth"):
            counts=[0]*4
            for k,s in rows[m][group].items():
                u=rows["uniform"][group][k]
                if s["choice"]!=u["choice"] or any(int(r["first"]) not in (32,33) for r in (u,s)):
                    counts[3]+=1
                    continue
                def margin(r):
                    return (float(r["logp_A"])-float(r["logp_B"]))*(1 if r["gold"]=="A" else -1)
                delta=margin(s)-margin(u)
                counts[0 if delta>1e-6 else 1 if delta< -1e-6 else 2]+=1
                details.append(dict(group=group,id=k,method=m,gold=s["gold"],choice=s["choice"],
                                    uniform_margin=margin(u),gated_margin=margin(s),difference=delta))
            lines.append(f"| {GROUPS[group]} | {NAMES[m]} | "+" | ".join(map(str,counts))+" |")
    with (root/"margins.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["group","id","method","gold","choice","uniform_margin","gated_margin","difference"])
        w.writeheader()
        w.writerows(sorted(details,key=lambda r:-abs(r["difference"])))
    lines+=["","[逐题分差](margins.csv)",""]
    (root/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print("\n".join(lines[:35]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    report(p.parse_args().root.resolve())
