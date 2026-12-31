"""Offline checks and paired analysis for Phase 6.5."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from phase64_report import DATA, decode, read

ARMS = {"base":"训练前","letter":"字母训练","plain":"名称训练"}
FORMATS = {"letter":"字母","plain":"无字母名称"}
ORDERS = ("orig","swap")
DIAG = ("nyu-0036","nyu-1162","nyu-0355")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_training(root, train_ids):
    summaries = {}
    previous = None
    for mode in FORMATS:
        folder = root/mode
        cfg = read(folder/"config.json")
        if cfg.pop("mode") != mode or cfg["train_sha256"] != sha(DATA/"train.jsonl"):
            raise ValueError("Training inputs changed")
        steps = read(folder/"steps.json")
        rows = read(folder/"rollouts.json")
        info = read(folder/"summary.json")
        order = [(r["step"],r["id"],r["order"]) for r in rows]
        if previous is not None and previous != (cfg,order):
            raise ValueError("Unmatched trials")
        previous = (cfg,order)
        if not (info["steps"]==len(steps)==32 and info["rollouts"]==len(rows)==256 and
                info["tokens"]==sum(len(r["response_ids"]) for r in rows) and
                info["reload_checked"] and info["teacher_anchor_drift"]<=1e-6 and
                info["final_sha256"]!=cfg["initial_sha256"]):
            raise ValueError("Invalid training summary")
        if {(sid,o) for _,sid,o in order}!={(sid,o) for sid in train_ids for o in ORDERS}:
            raise ValueError("Training coverage mismatch")
        for i,step in enumerate(steps,1):
            batch = rows[(i-1)*8:i*8]
            if (step["step"]!=i or any(r["step"]!=i or r["first_weight"]!=1 for r in batch)
                    or [r["order"] for r in batch]!=list(ORDERS)*4
                    or [r["id"] for r in batch[::2]]!=[r["id"] for r in batch[1::2]]):
                raise ValueError("Incorrect pairing")
            total = sum(len(r["response_ids"]) for r in batch)
            expected = sum(len(r["response_ids"])*r["mean_token_kl"] for r in batch)/total
            if step["tokens"]!=total or not math.isclose(expected,step["loss"],abs_tol=1e-6):
                raise ValueError("Loss mismatch")
        summaries[mode] = info
    return summaries


def collect(root):
    verified = read(root/"eval/verified.json")
    if (not verified["checkpoints_verified"] or verified["dev_sha256"]!=sha(DATA/"dev.jsonl")
            or set(verified["diagnostics"])!=set(DIAG)):
        raise ValueError("Evaluation verification failed")
    meta = read(DATA/"manifest.json")["examples"]
    train = {r["id"] for r in meta if r["split"]=="train"}
    dev = {r["id"] for r in meta if r["split"]=="dev"}
    if len(train)!=128 or len(dev)!=32 or len({r["scene"] for r in meta})!=160 or train & dev:
        raise ValueError("Scene overlap or incomplete split")
    summaries = check_training(root,train)
    meta = {r["id"]:r for r in meta}
    expected = {(sid,m,o) for sid in dev|set(DIAG) for m in FORMATS for o in ORDERS}
    by_arm = {}
    for arm in ARMS:
        rows = {}
        for line in (root/"eval"/(arm+".jsonl")).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            sid,m,o = key = r["id"],r["mode"],r["order"]
            if (key in rows or key not in expected or r["arm"]!=arm or
                    r["split"]!=("dev" if sid in dev else "train_diag")):
                raise ValueError("Invalid evaluation record")
            if not (0<=r["tv"]<=1 and 0<r["p_first"]<=1 and math.isfinite(r["kl"]) and r["kl"]>=-1e-9):
                raise ValueError("Invalid probability")
            opts = [x["name"] for x in meta[sid]["options"]]
            gold = opts["AB".index(meta[sid]["answer"])]
            obj, strict = decode(r,opts if o=="orig" else opts[::-1],m)
            rows[key] = dict(r, gold=gold, predicted=obj, strict=int(strict), correct=int(obj==gold))
        if rows.keys()!=expected:
            raise ValueError("Incomplete evaluation")
        by_arm[arm] = rows
    return summaries,by_arm


def compare(rows, baseline):
    if rows.keys()!=baseline.keys():
        raise ValueError("Unmatched evaluation keys")
    ids = sorted({key[0] for key in rows})
    mode, = {key[1] for key in rows}
    def both(data):
        return {sid for sid in ids if all(data[sid,mode,o]["correct"] for o in ORDERS)}
    now, before = both(rows),both(baseline)
    changes = {k:r["kl"]-baseline[k]["kl"] for k,r in rows.items()}
    omission = {sid:mean(v for k,v in changes.items() if k[0]!=sid)
                for sid in ids if len(ids)>1}
    delta = mean(changes.values())
    return dict(orig=sum(r["correct"] for k,r in rows.items() if k[2]=="orig"),
                delta=delta,leave_one_out=omission,
                sign_flips=[sid for sid,d in omission.items() if d*delta<0],
                swap=sum(r["correct"] for k,r in rows.items() if k[2]=="swap"),
                both=len(now), gained=sorted(now-before), lost=sorted(before-now),
                strict=sum(r["strict"] for r in rows.values()),
                changed=sum(r["predicted"]!=baseline[k]["predicted"] for k,r in rows.items()),
                raw_changed=sum(r["text"]!=baseline[k]["text"] for k,r in rows.items()),
                mean_kl=mean(r["kl"] for r in rows.values()),
                mean_tv=mean(r["tv"] for r in rows.values()),
                max_tv=max(r["tv"] for r in rows.values()),
                kl_down=sum(r["kl"]<baseline[k]["kl"]-1e-10 for k,r in rows.items()),
                kl_up=sum(r["kl"]>baseline[k]["kl"]+1e-10 for k,r in rows.items()))


def write(root):
    train,rows = collect(root)
    stats = {}
    for mode in FORMATS:
        group = {arm:{k:r for k,r in d.items() if r["split"]=="dev" and k[1]==mode}
                 for arm,d in rows.items()}
        stats[mode] = {arm:compare(group[arm],group["base"]) for arm in ARMS}
    with (root/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(rows["base"].values()))))
        writer.writeheader()
        for key in sorted(rows["base"]):
            for arm in ARMS:
                writer.writerow(rows[arm][key])
    (root/"summary.json").write_text(json.dumps(dict(train=train,dev=stats),indent=2,ensure_ascii=False),encoding="utf-8")
    report(root,train,rows,stats)


def report(root,train,rows,stats):
    lines = ["# Phase 6.5 · 回答格式对双顺序自蒸馏的影响","",
             "在 128 个训练场景上分别训练字母和无字母名称两组 LoRA。固定同一批 32 个开发场景，以两种问法分别评估基座和两个检查点。先比较同一问法下的训练前后表现。","",
             "## 开发集 · 学生只看 RGB 和问题","",
             "每道题的两个顺序都答对才计入「两次都对」。新增和失去均相对同一问法的基座。原图不变，选项交换后映射回实际物体评分。","",
             "| 评估问法 | 模型 | 原题对 | 换序对 | 两次都对 | 新增 / 失去 | 严格合规 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for m,name in FORMATS.items():
        for arm,label in ARMS.items():
            r=stats[m][arm]
            lines.append(f"| {name} | {label} | {r['orig']}/32 | {r['swap']}/32 | {r['both']}/32 | {len(r['gained'])} / {len(r['lost'])} | {r['strict']}/64 |")
    lines += ["","## 首个回答位置的概率变化","",
              "首位置 KL 是学生相对带深度教师的全词表反向 KL，越小表示分布越接近。TV 是训练后学生与基座分布的总变差距离，取各 token 概率差绝对值之和的一半。表中均值按 32 张图 × 2 种排列计算。","",
              "| 评估问法 | 模型 | 平均 KL | KL 降 / 升 | 平均 TV | 最大 TV | 完整文本改变 | 物体改变 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m,name in FORMATS.items():
        for arm,label in ARMS.items():
            r=stats[m][arm]
            lines.append(f"| {name} | {label} | {r['mean_kl']:.7f} | {r['kl_down']} / {r['kl_up']} | {r['mean_tv']:.7f} | {r['max_tv']:.7f} | {r['raw_changed']}/64 | {r['changed']}/64 |")
    lines+=["","首位置 KL 和 TV 不评价完整名称。完整回答沿用 Phase 6.4 的判读规则，忽略大小写和首尾空格。字母题接受一致的字母和物体名，名称题必须答出完整物体名，截断或矛盾计错。","",
            "### 单个场景对平均 KL 变化的影响","",
            "下表用训练后减去同问法的训练前均值。负数表示更接近教师。每次临时去掉一张图的两个顺序，共重新计算 32 次。所有正式分数都保留全部样本。","",
            "| 评估问法 | 训练组 | 全部场景差值 | 去掉一图后的差值范围 | 使方向反转的场景 |",
            "|---|---|---:|---:|---|"]
    for m,name in FORMATS.items():
        for arm in FORMATS:
            r=stats[m][arm]
            vals=r["leave_one_out"].values()
            flips="、".join(r["sign_flips"]) or "无"
            lines.append(f"| {name} | {ARMS[arm]} | {r['delta']:+.6f} | {min(vals):+.6f} 至 {max(vals):+.6f} | {flips} |")
    lines+=["","### 无法映射到候选物体的回答",""]
    for key,r in rows["base"].items():
        if r["split"]=="dev" and any(not rows[a][key]["predicted"] for a in ARMS):
            sid,mode,o=key
            label="原题" if o=="orig" else "换序"
            detail="，".join(f"{v}回答 {rows[a][key]['text']}（KL {rows[a][key]['kl']:.4f}）" for a,v in ARMS.items())
            lines.append(f"- [{sid}](../nyu-128/images/{sid}.png) · {FORMATS[mode]}问法，{label}，正确物体为 {r['gold']}。{detail}。")
    lines+=["","## 训练集诊断 · 不并入开发集","",
            "前两题是上一阶段两种问法下教师都能稳定答对、学生会错的样本。最后一题是单题过拟合实验用过的沙发题。下面按原顺序 / 换序列出实际输出。","",
            "| 场景 | 更近物体 | 问法 | 训练前 | 字母训练 | 名称训练 |","|---|---|---|---|---|---|"]
    for sid in DIAG:
        for m,name in FORMATS.items():
            gold=rows["base"][sid,m,"orig"]["gold"]
            items=[" / ".join(rows[a][sid,m,o]["text"].replace("\n"," ") for o in ORDERS) for a in ARMS]
            lines.append(f"| [{sid}](../nyu-128/images/{sid}.png) | {gold} | {name} | "+" | ".join(items)+" |")
    lines += ["","## 训练与核验","",
              "| 模型 | 优化步数 | 学生回答数 | 回答 token 数 | 峰值显存分配 | 训练时间 | 教师锚点最大变化 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m,r in train.items():
        lines.append(f"| [{ARMS[m]}]({m}/adapter.safetensors) | {r['steps']} | {r['rollouts']} | {r['tokens']} | {r['peak_gib']:.2f} GiB | {r['seconds']:.1f} 秒 | {r['teacher_anchor_drift']:.2g} |")
    lines += ["","- 同一 Qwen3-VL-2B-Instruct 基座，种子 42，末四层 q/v LoRA，秩 8，alpha 16。教师关闭 LoRA，学生每步贪心生成，最多 12 个 token。仅教师看深度，训练脚本不读取评分答案。",
              "- 每组一轮，每步 4 张图 × 两种排列，教师深度说明同步换序。对学生回答前缀上的完整词表反向 KL 按批内回答 token 平均，排除 EOS。AdamW 学习率 3e-5，权重衰减 0，梯度裁剪 1。",
              "- 检查初始参数指纹、样本顺序、训练覆盖、逐批损失、权重重载和教师锚点。开发集与训练集按场景去重。未测试独立留出集或 BLINK。",
              "- 字母和无字母两组同时改变提示与回答形式。单种子和小开发集只支持描述这一次实验，不能单独归因于梯度冲突变化。","",
              "[逐条评估记录](scores.csv) · [汇总结果](summary.json) · [字母训练日志](letter/steps.json) · [名称训练日志](plain/steps.json)"]
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    write(parser.parse_args().root.resolve())
