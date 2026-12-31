"""Post-hoc gate audit, paired transfer scores and comparison with stored Phase 6.6."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from phase66_report import ORDERS, SPLITS, jsonl, score, summarize
from phase67_gate import ARMS, BASE, DATA, freeze, read, sha

LABELS={"base":"训练前","full":"全量","kl":"高 KL","gate":"可靠性门控"}


def validate_training(out,plan):
    if plan!=freeze():
        raise ValueError("Selection or schedule differs from the frozen probes")
    ref=read(BASE/"config.json")
    summary={}
    for arm in ARMS:
        d=out/arm
        cfg=read(d/"config.json")
        if cfg["policy"]!=arm or cfg["selection_sha256"]!=sha(out/"selection.json"):
            raise ValueError("Selection changed")
        if any(cfg[k]!=ref[k] for k in ("initial_sha256","model","train_sha256","lr","lora","optimizer",
                                       "seed","weight_decay","scenes_per_step","max_new_tokens","objective")):
            raise ValueError("Unmatched baseline")
        r=read(d/"summary.json")
        rows=read(d/"rollouts.json")
        logs=read(d/"steps.json")
        expected=[(i//4+1,k,o) for i,k in enumerate(plan["schedule"][arm]) for o in ORDERS]
        if [(x["step"],x["id"],x["order"]) for x in rows]!=expected:
            raise ValueError("Unexpected training schedule")
        if not (r["steps"]==len(logs)==32 and r["rollouts"]==len(rows)==256 and r["reload_checked"]
                and r["teacher_anchor_drift"]<=1e-6 and r["final_sha256"]!=ref["initial_sha256"]
                and r["tokens"]==sum(len(x["response_ids"]) for x in rows)):
            raise ValueError("Unexpected training summary")
        for i,log in enumerate(logs):
            batch=rows[8*i:8*i+8]
            total=sum(len(x["response_ids"]) for x in batch)
            loss=sum(x["mean_token_kl"]*len(x["response_ids"]) for x in batch)/total
            if total!=log["tokens"] or not math.isclose(loss,log["loss"],abs_tol=1e-6):
                raise ValueError("Loss mismatch")
        summary[arm]=r
    return summary


def audit(rows,ids):
    # A reliable correction opportunity is a scene, not two independent questions.
    teacher=lambda r:r["teacher_forced"]==r["gold"]
    pairs=[[rows[k,o] for o in ORDERS] for k in ids]
    eligible=[k for k,p in zip(ids,pairs) if all(map(teacher,p)) and not all(r["correct"] for r in p)]
    return dict(n=len(ids),teacher_both=sum(all(map(teacher,p)) for p in pairs),opportunities=eligible,
                wrong_teacher=sum(not teacher(r) for p in pairs for r in p),
                useful=sum(teacher(r) and not r["correct"] for p in pairs for r in p),
                harmful=sum(not teacher(r) and r["correct"] for p in pairs for r in p))


def transfer(rows,base,keys):
    if not keys:
        return dict(n=0,fixed=0,mean_delta=None,closer=0)
    diffs=[rows[k]["p_gold"]-base[k]["p_gold"] for k in keys]
    return dict(n=len(keys),fixed=sum(rows[k]["correct"] for k in keys),
                mean_delta=mean(diffs),closer=sum(d>1e-6 for d in diffs))


def collect(out):
    plan=read(out/"selection.json")
    training=validate_training(out,plan)
    check=read(out/"eval/verified.json")
    old=read(BASE/"eval/verified.json")
    if not (check["dev_sha256"]==old["dev_sha256"]==sha(DATA/"dev.jsonl")
            and old["epochs"]["1"]==read(BASE/"epoch1/summary.json")["final_sha256"]
            and all(check["weights"][a]==training[a]["final_sha256"] for a in ARMS)):
        raise ValueError("Incompatible evaluations")
    meta=read(DATA/"manifest.json")["examples"]
    if len(meta)!=160 or len({m["scene"] for m in meta})!=160:
        raise ValueError("Scene overlap")
    meta={m["id"]:m for m in meta}
    sets={s:sorted(k for k,m in meta.items() if m["split"]==s) for s in SPLITS}
    if set(sets["train"])!=plan["scores"].keys() or len(sets["dev"])!=32:
        raise ValueError("Unexpected split")
    paths={"base":BASE/"eval/epoch0.jsonl","full":BASE/"eval/epoch1.jsonl",
           **{a:out/f"eval/{a}.jsonl" for a in ARMS}}
    results={s:{} for s in SPLITS}
    for arm,path in paths.items():
        raw=jsonl(path)
        if len(raw)!=320 or any(r["split"]!=meta[r["id"]]["split"] for r in raw):
            raise ValueError("Invalid split")
        if arm in ARMS and any(r["arm"]!=arm for r in raw):
            raise ValueError("Invalid arm")
        for split in SPLITS:
            rows={(r["id"],r["order"]):score(dict(r,epoch=0 if arm=="base" else 1),meta[r["id"]])
                  for r in raw if r["split"]==split}
            if rows.keys()!={(k,o) for k in sets[split] for o in ORDERS}:
                raise ValueError("Incomplete evaluation")
            for k,r in rows.items():
                r.pop("epoch")
                r.update(arm=arm)
                if arm!="base" and abs(r["teacher_p_gold"]-results[split]["base"][k]["teacher_p_gold"])>1e-6:
                    raise ValueError("Frozen teacher changed")
            results[split][arm]=rows
    base=results["train"]["base"]
    pools={"full":sets["train"],**plan["groups"]}
    selection={m:audit(base,ids) for m,ids in pools.items()}
    # Count error exposures including repeats, in addition to distinct orderings.
    for arm in ARMS:
        selection[arm]["exposures"]=audit(base,plan["schedule"][arm])["wrong_teacher"]
    stats={}
    for split,arms in results.items():
        before=arms["base"]
        useful=[k for k,r in before.items() if not r["correct"] and r["gold"]==r["teacher_forced"]]
        stable=audit(before,sets[split])["opportunities"]
        stats[split]={}
        for arm,rows in arms.items():
            stats[split][arm]=dict(summarize(rows,before),transfer=transfer(rows,before,useful),
                                    stable_fixed=sum(all(rows[k,o]["correct"] for o in ORDERS) for k in stable))
    return dict(training=training,selection=selection,stats=stats),results


def export(out,info,results):
    (out/"summary.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    with (out/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(results["dev"]["base"].values()))))
        writer.writeheader()
        for split,arms in results.items():
            for k in sorted(arms["base"]):
                for arm in LABELS:
                    writer.writerow(arms[arm][k])
    plan=read(out/"selection.json")
    scenes={sid:{a:[rr[a][sid,o] for o in ORDERS] for a in LABELS}
            for rr in results.values() for sid,o in rr["base"] if o=="orig"}
    payload=json.dumps(dict(info,scenes=scenes,plan=plan,labels=LABELS),ensure_ascii=False,allow_nan=False)
    template=Path(__file__).with_name("phase67_view.html").read_text(encoding="utf-8")
    (out/"index.html").write_text(template.replace("__DATA__",payload.replace("<","\\u003c")),encoding="utf-8")
    counts={arm:Counter(plan["schedule"][arm]) for arm in ARMS}
    with (out/"audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["id","stable","support","keep","kl","gate_count","kl_count",
                                            "teacher_both","student_both","opportunity"])
        writer.writeheader()
        for k,d in sorted(plan["scores"].items()):
            rr=[results["train"]["base"][k,o] for o in ORDERS]
            writer.writerow(dict(d,id=k,gate_count=counts["gate"][k],kl_count=counts["kl"][k],
                                 teacher_both=int(all(r["teacher_forced"]==r["gold"] for r in rr)),
                                 student_both=int(all(r["correct"] for r in rr)),
                                 opportunity=int(k in info["selection"]["full"]["opportunities"])))


def report(out,info,results):
    plan=read(out/"selection.json")
    sel,stats=info["selection"],info["stats"]
    shared=len(set(plan["groups"]["gate"]) & set(plan["groups"]["kl"]))
    lines=["# Phase 6.7 · 筛掉不可靠的教师信号后，学生能纠正多少错误？","",
           "[逐题查看图片与概率](index.html) · [逐题筛选记录](audit.csv) · [训练前冻结的名单](selection.json) · [逐条回答](scores.csv) · [汇总数据](summary.json)","",
           "## 训练题筛选质量","",
           "按场景比较教师在原顺序与同步换序下是否都选对。稳定纠错题指教师两次都对、学生至少错一次。按单次排列计数时，教师选对且学生答错算一次纠错机会。","",
           "| 筛选策略 | 场景数 | 教师两次都对 | 保留稳定纠错题 | 保留单次纠错机会 | 教师选错次数 | 教师错且学生对 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ("full","kl","gate"):
        r=sel[a]
        lines.append(f"| {LABELS[a]} | {r['n']} | {r['teacher_both']}/{r['n']} | {len(r['opportunities'])}/{len(sel['full']['opportunities'])} | {r['useful']}/{sel['full']['useful']} | {r['wrong_teacher']}/{2*r['n']} | {r['harmful']} |")
    lines+=["",f"重复采样后，每组均有 256 次学生回答。高 KL 组对应教师选错的排列共出现 {sel['kl']['exposures']} 次，门控组 {sel['gate']['exposures']} 次。这里按冻结教师的 A/B 首选统计，不能据此计算有害梯度的大小。","",
            "## 相同训练预算下的表现","",
            "每行都在对应的完整数据集上评估，包含训练门控排除的场景。学生推理时看原图和问题。双序都对要求两次生成都选对实际物体，新增和失去相对训练前按场景计算。","",
            "| 数据 | 模型 | 原题对 | 换序对 | 双序都对 | 新增 / 失去 | 选同一物体 | 首位置平均 KL | 灰图改选 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("dev","train"):
        for a,label in LABELS.items():
            r=stats[split][a]
            n=r["n"]
            lines.append(f"| {SPLITS[split]} | {label} | {r['orig']}/{n} | {r['swap']}/{n} | {r['both']}/{n} | {len(r['gained'])} / {len(r['lost'])} | {r['consistent']}/{n} | {r['mean_kl']:.6f} | {r['gray_flip']}/{2*n} |")
    lines+=["","KL 取学生到冻结教师的全词表反向 KL。灰图改选表示移除原图内容后 A/B 强制选择改变，平局取 A。","",
            "## 学生在教师有机会纠正的题上学到了什么？","",
            "对各组使用同一批训练前学生错、教师对的排列。概率仅在 A/B 内归一化。报告平均变化和实际答对次数，避免把概率上升等同于纠正错误。","",
            "| 数据 | 训练方式 | 正确选项平均概率变化 | 纠正次数 | 稳定纠错题中两次都答对 |",
            "|---|---|---:|---:|---:|"]
    for split in ("dev","train"):
        eligible=audit(results[split]["base"],sorted({k[0] for k in results[split]["base"]}))["opportunities"]
        for a in ("full","kl","gate"):
            r=stats[split][a]
            t=r["transfer"]
            rate=f"{t['mean_delta']*100:+.2f} 个百分点" if t["n"] else "—"
            lines.append(f"| {SPLITS[split]} | {LABELS[a]} | {rate} | {t['fixed']}/{t['n']} | {r['stable_fixed']}/{len(eligible)} |")
    for split in ("dev","train"):
        arms=results[split]
        lines+=["",f"### {SPLITS[split]} · 纠错机会逐条核对","",
                "| 场景 | 顺序 | 正确物体 | 基座 | 全量 | 高 KL | 门控 | 教师 |",
                "|---|---|---|---:|---:|---:|---:|---:|"]
        for key,r in sorted(arms["base"].items()):
            if r["correct"] or r["teacher_forced"]!=r["gold"]:
                continue
            sid,order=key
            vals=[arms[a][key]["p_gold"] for a in LABELS]+[r["teacher_p_gold"]]
            lines.append(f"| [{sid}](../nyu-128/images/{sid}.png) | {'原题' if order=='orig' else '换序'} | {r['gold']} | "+" | ".join(f"{x:.2%}" for x in vals)+" |")
    prev=DATA.parent/"phase64-01"
    old=read(prev/"config.json")
    cfg=read(BASE/"config.json")
    if any(old[k]!=cfg[k] for k in ("model","train_sha256","initial_sha256","lora")):
        raise ValueError("Incompatible Phase 6.4 gradients")
    cosine={x["id"]:x["letter"]["cosine"] for x in jsonl(prev/"raw.jsonl")}
    lines+=["","## 稳定纠错题与初始梯度","",
            "下表使用 Phase 6.4 在同一初始权重上测得的首位置梯度余弦。负值表明两个排列的梯度存在冲突，不能据此直接断定更新失败的原因。两组入选次数按场景计，每次都同时训练两个顺序。概率列只展示基座答错的排列。","",
            "| 训练题 | 顺序 | 梯度余弦 | 门控 / 高 KL 次数 | 基座 | 高 KL | 门控 |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for sid in sel["full"]["opportunities"]:
        for order in ORDERS:
            k=sid,order
            r=results["train"]["base"][k]
            if r["correct"]:
                continue
            name="原题" if order=="orig" else "换序"
            freq=" / ".join(str(plan["schedule"][a].count(sid)) for a in ARMS)
            probs=" | ".join(f"{results['train'][a][k]['p_gold']:.2%}" for a in ("base","kl","gate"))
            lines.append(f"| {sid} | {name} | {cosine[sid]:.4f} | {freq} | {probs} |")
    lines+=["","## 复核方法与限制","",
            "- 门控仅使用 Phase 6.1 的训练集冻结分布。同步交换选项和教师深度说明，映射回物体后教师必须严格偏向同一物体，平局剔除。原顺序下仅交换深度数值时，教师对其原选择的支持度须下降至少 10 个百分点。没有在换序上再次测量交换深度。",
            "- 对照组按原顺序的首位置全词表反向 KL 从大到小取等量样本。筛选与训练不读取评分答案。此前已看过同一数据的诊断结果，本实验是探索性对照。",
            f"- 两组重合 {shared} 题。每组每题重复 5 或 6 次，共同题在完全相同的步数和批次位置出现。全量基线复用 Phase 6.6 第 1 轮，每题只出现一次。全量与子集之间也存在重复频率和覆盖面的差异。",
            "- 基座 Qwen3-VL-2B-Instruct。每组从相同 LoRA 权重和新 AdamW 开始，种子 42，学习率 3e-5，末四层 q/v，秩 8、alpha 16。每步 4 张图 × 两种排列，32 步。用当前学生生成的回答按非 EOS token 平均完整词表反向 KL。教师关闭 LoRA。",
            "- 教师是否正确按 A/B 强制选择计算。学生按完整生成文本判读。开发集曾用于诊断，共 32 个场景。没有使用独立留出集或 BLINK，单种子结果不能证明泛化。","",
            "| 训练方式 | 回答 token | 峰值显存 | 训练时间 | 教师锚点变化 |","|---|---:|---:|---:|---:|"]
    for a in ARMS:
        r=info["training"][a]
        lines.append(f"| [{LABELS[a]}]({a}/adapter.safetensors) | {r['tokens']} | {r['peak_gib']:.2f} GiB | {r['seconds']:.1f} 秒 | {r['teacher_anchor_drift']:.2g} |")
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    out=parser.parse_args().out.resolve()
    info,results=collect(out)
    export(out,info,results)
    report(out,info,results)
    print(out/"report.md")
