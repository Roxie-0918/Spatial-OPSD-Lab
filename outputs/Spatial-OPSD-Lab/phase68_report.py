"""Audit paired updates and separate local gradient alignment from actual answers."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean,median

from phase66_report import ORDERS, SPLITS, jsonl, score, summarize
from phase67_gate import BASE, DATA, read, sha
from phase67_report import audit,transfer

PRIOR=DATA.parent/"phase67-01"
ARMS=("ordinary","pcgrad")
LABEL={"base":"训练前","ordinary":"普通累加","pcgrad":"配对 PCGrad"}


def count_pairs(rows):
    aligned=lambda r:all(r[k] is not None and r[k]>0 for k in ("step_a","step_b"))
    return dict(n=len(rows),before=sum((x["cos_before"] or 0)<0 for x in rows),
                after=sum((x["cos_after"] or 0)<0 for x in rows),
                aligned=sum(aligned(x) for x in rows),
                opposite=sum((x[k] or 0)<0 for x in rows for k in ("step_a","step_b")),
                undefined=sum(x["cos_after"] is None for x in rows),
                median_before=median(x["cos_before"] for x in rows if x["cos_before"] is not None),
                median_after=median(x["cos_after"] for x in rows if x["cos_after"] is not None))


def validate(out):
    schedule=read(out/"schedule.json")
    if schedule!=read(PRIOR/"selection.json")["schedule"]["gate"] or len(schedule)!=128:
        raise ValueError("Unmatched sample schedule")
    ref=read(PRIOR/"gate/config.json")
    train,pairs={},{}
    for arm in ARMS:
        d=out/arm
        cfg=read(d/"config.json")
        if cfg["method"]!=arm or any(cfg[k]!=v for k,v in ref.items() if k not in ("gpu","script_sha256")):
            raise ValueError("Mismatched training setup")
        logs=read(d/"steps.json")
        roll=read(d/"rollouts.json")
        pairs[arm]=read(d/"pairs.json")
        stats=read(d/"summary.json")
        if not (stats["steps"]==len(logs)==32 and stats["rollouts"]==len(roll)==256 and
                stats["tokens"]==sum(len(x["response_ids"]) for x in roll) and
                stats["reload_checked"] and stats["teacher_anchor_drift"]<=1e-6 and
                stats["final_sha256"]!=cfg["initial_sha256"]):
            raise ValueError("Training not verified")
        if [(r["step"],r["id"]) for r in pairs[arm]]!=[(i//4+1,k) for i,k in enumerate(schedule)]:
            raise ValueError("Mismatched pairs")
        if [(r["step"],r["id"],r["order"]) for r in roll]!=[(i//4+1,k,o) for i,k in enumerate(schedule) for o in ORDERS]:
            raise ValueError("Mismatched trajectories")
        for j,step in enumerate(logs):
            batch=roll[j*8:j*8+8]
            n=sum(len(x["response_ids"]) for x in batch)
            loss=sum(x["mean_token_kl"]*len(x["response_ids"]) for x in batch)/n
            if not (n==step["tokens"] and math.isclose(loss,step["loss"],abs_tol=1e-6)
                    and 0<step["update_norm"]<math.inf):
                raise ValueError("Loss or step mismatch")
        for p in pairs[arm]:
            a,b=p["cos_before"],p["cos_after"]
            for k in ("cos_before","cos_after","step_a","step_b"):
                if p[k] is not None and not abs(p[k])<=1+1e-9:
                    raise ValueError("Invalid cosine")
            if a is not None and b is not None and not math.isclose(b,abs(a) if arm=="pcgrad" else a,abs_tol=1e-7):
                raise ValueError("Incorrect projection")
        train[arm]=dict(stats,**count_pairs(pairs[arm]))
    for a,b in zip(pairs["ordinary"][:4],pairs["pcgrad"][:4]):
        for k in ("norm_a","norm_b","cos_before"):
            if not math.isclose(a[k],b[k],abs_tol=1e-6,rel_tol=1e-5):
                raise ValueError("Initial gradients differ")
    return train,pairs


def evaluate(out,train):
    ver=read(out/"eval/verified.json")
    if ver["dev_sha256"]!=sha(DATA/"dev.jsonl") or any(
            ver["weights"][a]!=train[a]["final_sha256"] for a in ARMS):
        raise ValueError("Evaluation mismatch")
    meta=read(DATA/"manifest.json")["examples"]
    if len({r["scene"] for r in meta})!=160:
        raise ValueError("Overlapping scenes")
    meta={r["id"]:r for r in meta}
    sets={s:sorted(k for k,r in meta.items() if r["split"]==s) for s in SPLITS}
    if list(map(len,sets.values()))!=[128,32]:
        raise ValueError("Unexpected split sizes")
    data={s:{} for s in SPLITS}
    for arm in LABEL:
        raw=jsonl(BASE/"eval/epoch0.jsonl" if arm=="base" else out/f"eval/{arm}.jsonl")
        if len(raw)!=320 or any(r["split"]!=meta[r["id"]]["split"] or r.get("arm","base")!=arm for r in raw):
            raise ValueError("Bad split or arm")
        for split,ids in sets.items():
            rows={(r["id"],r["order"]):score(dict(r,epoch=int(arm!="base")),meta[r["id"]]) for r in raw if r["split"]==split}
            if rows.keys()!={(k,o) for k in ids for o in ORDERS}:
                raise ValueError("Incomplete scores")
            for key,r in rows.items():
                r.pop("epoch")
                r["arm"]=arm
                if arm!="base" and not math.isclose(r["teacher_p_gold"],data[split]["base"][key]["teacher_p_gold"],abs_tol=1e-6):
                    raise ValueError("Teacher changed")
            data[split][arm]=rows
    stats={}
    for split,group in data.items():
        base=group["base"]
        stable=audit(base,sets[split])["opportunities"]
        useful=[k for k,r in base.items() if not r["correct"] and r["teacher_forced"]==r["gold"]]
        stats[split]={}
        for arm,rows in group.items():
            stats[split][arm]=dict(summarize(rows,base),transfer=transfer(rows,base,useful),
                                  stable_fixed=[k for k in stable if all(rows[k,o]["correct"] for o in ORDERS)])
    return stats,data


def export(out):
    train,pairs=validate(out)
    stats,data=evaluate(out,train)
    stable=audit(data["train"]["base"],sorted({k[0] for k in data["train"]["base"]}))["opportunities"]
    subset={a:count_pairs([p for p in pairs[a] if p["id"] in stable]) for a in ARMS}
    info=dict(train=train,stable_ids=stable,stable_pairs=subset,scores=stats)
    (out/"summary.json").write_text(json.dumps(info,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    with (out/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["arm","stable_opportunity",*pairs["ordinary"][0]])
        writer.writeheader()
        for i in range(128):
            for a in ARMS:
                r=pairs[a][i]
                writer.writerow(dict(r,arm=a,stable_opportunity=int(r["id"] in stable)))
    with (out/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(data["dev"]["base"].values()))))
        writer.writeheader()
        for s in SPLITS:
            for key in sorted(data[s]["base"]):
                for arm in LABEL:
                    writer.writerow(data[s][arm][key])
    report(out,info,data,pairs)


def report(out,info,data,pairs):
    train,stats,stable=info["train"],info["scores"],info["stable_ids"]
    lines=["# Phase 6.8 · 投影冲突梯度后，学生改选了吗？","",
           "[逐题查看](index.html) · [配对梯度](pairs.csv) · [逐条评估](scores.csv) · [汇总数据](summary.json)","",
           "## 学生答题结果","",
           "双序都对要求交换选项前后都答对同一物体。新增和失去均相对训练前统计。原图上对完整生成评分，灰图只取首位置 A/B 强制选择。","",
           "| 数据 | 模型 | 原题对 | 换序对 | 双序都对 | 新增 / 失去 | 原图换灰图后改选 | 首位置平均 KL |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s in ("dev","train"):
        for arm,label in LABEL.items():
            r=stats[s][arm]
            n=r["n"]
            lines.append(f"| {SPLITS[s]} | {label} | {r['orig']}/{n} | {r['swap']}/{n} | {r['both']}/{n} | {len(r['gained'])} / {len(r['lost'])} | {r['gray_flip']}/{2*n} | {r['mean_kl']:.6f} |")
    lines+=["","## 梯度冲突与实际更新","",
            "每次出现同一场景，分别计算两种排列的完整回答损失梯度。余弦为负记一次冲突。最后一列要求两条原始梯度与参数变化的反方向都成锐角，即按局部一阶近似，两项损失都将降低。它不保证实际损失下降。","",
            "| 范围 | 训练方式 | 处理前冲突 | 处理后冲突 | 处理前余弦中位数 | 处理后余弦中位数 | 实际更新同时有利 |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for name,source in (("全部训练配对",train),("稳定纠错题",info["stable_pairs"])):
        for arm in ARMS:
            r=source[arm]
            n=r["n"]
            lines.append(f"| {name} | {LABEL[arm]} | {r['before']}/{n} | {r['after']}/{n} | {r['median_before']:.4f} | {r['median_after']:.4f} | {r['aligned']}/{n} |")
    lines+=["","24 个场景共出现 128 次，每次有两个排列。每步合并 4 个场景，再裁剪梯度并用 AdamW 更新。同一步中的 4 个场景共享一次参数变化。题内投影不能保证合并和优化器处理后仍同时有利。重复出现的样本不能视为独立样本。","",
            "## 教师能纠正学生的题","",
            "稳定纠错题指教师在两个排列中都选对，基座至少错一次。标签仅供事后分析。下表列出这 7 道训练题在所有排列上的完整回答，按原题 / 换序排列。","",
            "| 场景 | 正确物体 | 训练前 | 普通累加 | PCGrad | PCGrad 更新同时有利 |",
            "|---|---|---|---|---|---:|"]
    for sid in stable:
        rows=data["train"]
        r=rows["base"][sid,"orig"]
        items=[" / ".join(rows[a][sid,o]["predicted"] or "无法判读" for o in ORDERS) for a in LABEL]
        q=count_pairs([p for p in pairs["pcgrad"] if p["id"]==sid])
        lines.append(f"| [{sid}](../nyu-128/images/{sid}.png) | {r['gold']} | "+" | ".join(items)+f" | {q['aligned']}/{q['n']} |")
    lines+=["","### 基座选错且教师选对的单次排列","",
            "每一行只跟踪一种排列。下表包含完整训练集和开发集的纠错机会，即使该场景未被门控选中也保留。百分比是正确物体在 A/B 内归一化的概率。","",
            "| 数据 | 场景 | 顺序 | 参加训练 | 正确物体 | 训练前 | 普通累加 | PCGrad | 教师 |",
            "|---|---|---|---|---|---:|---:|---:|---:|"]
    pool=set(read(out/"schedule.json"))
    for split in ("dev","train"):
        for k,r in sorted(data[split]["base"].items()):
            if r["correct"] or r["teacher_forced"]!=r["gold"]:
                continue
            probs=[data[split][a][k]["p_gold"] for a in LABEL]+[r["teacher_p_gold"]]
            lines.append(f"| {SPLITS[split]} | {k[0]} | {'原题' if k[1]=='orig' else '换序'} | {'是' if k[0] in pool else '否'} | {r['gold']} | "+" | ".join(f"{x:.2%}" for x in probs)+" |")
    if (out/"external/summary.json").is_file():
        ext=read(out/"external/summary.json")
        protocol=read(out/"external/protocol.json")
        if protocol["adapters"]!={a:train[a]["final_sha256"] for a in ARMS}:
            raise ValueError("External checkpoint mismatch")
        lines+=["","## 锁定权重后的留出与外部评估","",
                "| 模型 | NYU 留出 | BLINK 原顺序 | BLINK B 行在前 | BLINK 两序都对 | 无法判读 |",
                "|---|---:|---:|---:|---:|---:|"]
        for a,name in LABEL.items():
            x=ext[a]
            lines.append(f"| {name} | {x['nyu']['correct']}/16 | {x['blink']['correct']}/124 | {x['blink_ba']['correct']}/124 | {x['both']['correct']}/124 | {x['unparsed']} |")
        lines+=["","[外部评估逐条结果](external/scores.csv) · BLINK 只调换文字选项的显示顺序，保留图中 A/B 的含义。两个排列来自同一批 124 题。此前阶段也报告过这些基准。"]
    lines+=["","## 设置与边界","",
            "- 本次把 [Yu 等的 PCGrad 算法](https://arxiv.org/abs/2001.06782) 应用于同一图片的两种排列。若原始梯度 a 与 b 的内积为负，分别计算 a′ = a − (a·b / ‖b‖²)b 与 b′ = b − (a·b / ‖a‖²)a。两次计算都用未修改的向量，其他情况保持原样。投影只在同图内进行。",
            "- 两组均重新训练，沿用 Phase 6.7 门控的相同 24 题和出现顺序，同一初始 LoRA、种子 42、学习率 3e-5、32 步。教师冻结且额外看深度，学生自行生成回答。每条回答的全词表反向 KL 求和后除以同一批次的回答 token 总数，排除 EOS。两组的后续生成可以不同。",
            "- 训练时的梯度来自完整回答。评估时 KL 只看首位置。灰图干预同时改变了图像分布。训练前 NYU 训练集和开发集结果复用 Phase 6.6 的基座记录。单种子、开发集多次使用，留出集和 BLINK 不参与训练。",
            "- 复现差异：Phase 6.7 门控组在训练题 nyu-0355 原顺序曾给沙发 53.12%，本次普通组重跑回到 50% 平局。两次生成轨迹有一条文本不同。未确定差异来源，不能把此前单题的变化视为稳定收益。","",
            "| 检查点 | 回答 token 数 | 峰值显存 | 训练耗时 | 教师锚点变化 |","|---|---:|---:|---:|---:|"]
    for a,r in train.items():
        lines.append(f"| [{LABEL[a]}]({a}/adapter.safetensors) | {r['tokens']} | {r['peak_gib']:.2f} GiB | {r['seconds']:.1f} 秒 | {r['teacher_anchor_drift']:.2g} |")
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    scenes={sid:{a:[rr[a][sid,o] for o in ORDERS] for a in LABEL}
            for rr in data.values() for sid,order in rr["base"] if order=="orig"}
    payload=json.dumps(dict(info,scenes=scenes,labels=LABEL,pairs=pairs),ensure_ascii=False,allow_nan=False)
    template=Path(__file__).with_name("phase68_view.html").read_text(encoding="utf-8")
    (out/"index.html").write_text(template.replace("__DATA__",payload.replace("<","\\u003c")),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    export(parser.parse_args().out.resolve())
