"""Offline scoring. Never pass manifest answers to the GPU probe."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

from phase61_probe import DATA, ROOT

MODES = {"letter":"字母作答", "name":"保留 A/B，要求名称", "plain":"去掉 A/B，要求名称"}
ROLES = {"student":"学生", "teacher":"教师"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decode(raw, options, mode):
    """Return canonical object and strict format flag. Reject contradictory answers."""
    text = raw["text"].strip().casefold()
    if not raw["eos"]:
        return "", False
    if text in options:
        return text, mode != "letter"
    if mode == "plain":
        return "", False
    match = re.fullmatch(r"([ab])(?:[.:)]\s*(.*))?", text)
    if not match:
        return "", False
    obj = options["ab".index(match[1])]
    if match[2] and match[2] != obj:
        return "", False
    return obj, mode == "letter" and len(text) == 1


def score(record, meta, mode):
    opts = [x["name"] for x in meta["options"]]
    gold = opts["AB".index(meta["answer"])]
    data = record[mode]
    row = dict(id=record["id"], mode=mode, a=opts[0], b=opts[1], gold=gold, cosine=data["cosine"])
    if row["cosine"] is not None and not -1.000001 <= row["cosine"] <= 1.000001:
        raise ValueError("Out-of-range cosine")
    for order, options in (("orig",opts), ("swap",opts[::-1])):
        part = data[order]
        for metric in ("kl","norm"):
            if not math.isfinite(part[metric]):
                raise ValueError("Invalid measurement")
            row[order+"_"+metric] = part[metric]
        for role in ROLES:
            key = role+"_"+order
            response = part[role]
            obj, strict = decode(response, options, mode)
            row[key+"_raw"] = response["text"]
            row[key] = obj
            row[key+"_strict"] = int(strict)
    for role in ROLES:
        a, b = row[role+"_orig"], row[role+"_swap"]
        row[role+"_both"] = int(a == b == gold)
        row[role+"_consistent"] = int(bool(a) and a == b)
    row["opportunity"] = int(row["teacher_both"] and not row["student_both"])
    row["risk"] = int(row["student_both"] and not row["teacher_both"])
    a, b = row["orig_norm"], row["swap_norm"]
    row["pair_norm"] = math.sqrt(max(0., a*a + b*b + 2*a*b*(row["cosine"] or 0)))/2
    return row


def load_run(out, modes):
    cfg = read(out/"config.json")
    if tuple(cfg.get("modes", ["letter","name"])) != tuple(modes):
        raise ValueError("Unexpected conditions")
    if cfg["train_sha256"] != hashlib.sha256((DATA/"train.jsonl").read_bytes()).hexdigest():
        raise ValueError("Training data changed")
    verified = read(out/"verified.json")
    rows = [json.loads(s) for s in (out/"raw.jsonl").read_text(encoding="utf-8").splitlines()]
    if not verified["unchanged"] or verified["rows"] != len(rows) or len(rows) != 128:
        raise ValueError("Incomplete diagnostics")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate scene")
    return cfg, {r["id"]:r for r in rows}


def collect(out):
    cfg, raw = load_run(out, ["letter","name"])
    other, plain = load_run(out/"plain", ["plain"])
    for k in ("model","initial_sha256","seed","train_sha256","lora","torch","transformers","name","max_new_tokens"):
        if cfg[k] != other[k]:
            raise ValueError("Inconsistent run settings: "+k)
    meta = {r["id"]:r for r in read(DATA/"manifest.json")["examples"] if r["split"]=="train"}
    if not meta.keys() == raw.keys() == plain.keys():
        raise ValueError("Split mismatch")
    # Cross-check the unchanged letter prompts against two earlier experiments.
    previous = ROOT/"runs/phase63-01"
    baseline = read(previous/"gradients.json")["base"]["cosine"]
    if cfg["initial_sha256"] != read(previous/"single/config.json")["initial_sha256"]:
        raise ValueError("Phase 6.3 adapter initialization differs")
    delta = abs(raw["nyu-0355"]["letter"]["cosine"]-baseline)
    with (ROOT/"runs/phase61-nyu-01/train.csv").open(encoding="utf-8-sig") as f:
        reference = {r["id"]:r for r in csv.DictReader(f)}
    mismatches = sum(row["letter"][order][role]["ids"][0] != int(reference[key][col+"_first"])
                     for key,row in raw.items() for order, role, col in (
                         ("orig","student","student"),("swap","student","student_swap"),
                         ("orig","teacher","teacher"),("swap","teacher","both")))
    rows = {mode:[score((plain if mode=="plain" else raw)[k],meta[k],mode) for k in meta]
            for mode in MODES}
    return rows, dict(delta=delta, mismatches=mismatches)


def summary(rows):
    values = [r["cosine"] for r in rows if r["cosine"] is not None]
    result = dict(total=len(rows), defined=len(values), negative=sum(c<0 for c in values),
                  median=median(values) if values else None,
                  opportunity=sum(r["opportunity"] for r in rows), risk=sum(r["risk"] for r in rows),
                  pair_norm=median(r["pair_norm"] for r in rows))
    for role in ROLES:
        answers = [(r, role+"_"+order) for r in rows for order in ("orig","swap")]
        result[role] = dict(strict=sum(r[k+"_strict"] for r,k in answers),
            valid=sum(bool(r[k]) for r,k in answers),
            orig=sum(r[role+"_orig"]==r["gold"] for r in rows),
            swap=sum(r[role+"_swap"]==r["gold"] for r in rows),
            both=sum(r[role+"_both"] for r in rows),
            consistent=sum(r[role+"_consistent"] for r in rows))
    return result


def compare(left, right):
    pairs = list(zip(left,right,strict=True))
    if any(a["id"]!=b["id"] for a,b in pairs):
        raise ValueError("Mismatched scenes")
    valid = [(a["cosine"],b["cosine"]) for a,b in pairs if None not in (a["cosine"], b["cosine"])]
    return dict(resolved=sum(a<0<=b for a,b in valid), new=sum(b<0<=a for a,b in valid),
                improved=sum(a["cosine"] is not None and b["cosine"] is not None and b["cosine"]>a["cosine"] for a,b in pairs),
                gained=sum(a["student_both"]<b["student_both"] for a,b in pairs),
                lost=sum(a["student_both"]>b["student_both"] for a,b in pairs))


def render(out, rows, info):
    stats, contrasts, checks = info["stats"], info["versus_letter"], info["checks"]
    lines = ["# Phase 6.4 · 去掉选项字母，换序时的梯度还会冲突吗？","",
             "NYU Depth V2 自建训练题 128 道，每道题用原顺序和换序各问一次。学生只看原图和问题，冻结教师还看到深度数值。比较同一个 2B 基座的三种提问方式，未更新参数。","",
             "## 先看选对了多少物体","",
             "每一列按场景计数。换序后把答案映射回物体。两次选了同一个物体也可能两次都错。","",
             "| 问法 | 模型 | 原题答对 | 换序答对 | 两次选同一物体 | 两次都答对 |",
             "|---|---|---:|---:|---:|---:|"]
    for m,title in MODES.items():
        for k,role in ROLES.items():
            r=stats[m][k]
            lines.append(f"| {title} | {role} | {r['orig']}/128 | {r['swap']}/128 | {r['consistent']}/128 | {r['both']}/128 |")
    lines += ["","## 教师有多少机会纠正学生？","",
              "用离线答案检查教师在两种排列下是否都答对。下表只用于评估，不能把正确答案筛选结果直接当成无答案标签的训练门控。","",
              "| 问法 | 教师两次都对、学生至少错一次 | 学生两次都对、教师至少错一次 |","|---|---:|---:|"]
    for m,title in MODES.items():
        lines.append(f"| {title} | {stats[m]['opportunity']} | {stats[m]['risk']} |")
    lines += ["","## 梯度方向和回答格式","",
              "每道题单独计算两个排列下首个回答位置的全词表反向 KL 对 LoRA 参数的梯度，比较它们的余弦。负值表示方向有冲突，接近零时冲突可能很弱。余弦不代表更新幅度，也不等于答题准确率。","",
              "| 问法 | 余弦 < 0 | 余弦 < −0.5 | 余弦中位数 | 学生严格合规 | 教师严格合规 | 学生可判读 | 教师可判读 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m,title in MODES.items():
        s=stats[m]
        a,b=s["student"],s["teacher"]
        strong=sum(r["cosine"] is not None and r["cosine"]<-.5 for r in rows[m])
        lines.append(f"| {title} | {s['negative']}/{s['defined']} | {strong}/{s['defined']} | {s['median']:.3f} | {a['strict']}/256 | {b['strict']}/256 | {a['valid']}/256 | {b['valid']}/256 |")
    lines += ["","严格合规要求只写指定的字母或完整物体名，忽略大小写和首尾空格。计分时允许带字母的题回答字母、物体名或一致的字母加名称。无字母题仅接受完整物体名。矛盾、截断、无法判读均按错计。−0.5 是辅助观察阈值。","",
              "两个顺序等权平均后的首位置梯度范数中位数为 " + "，".join(f"{MODES[k]} {v['pair_norm']:.5g}" for k,v in stats.items()) + "。这是由向量长度和夹角计算的原始梯度，尚未经过优化器处理。","",
              "### 与字母组逐题配对","",
              "| 问法 | 负变非负 | 非负变负 | 新增两次都答对 | 失去两次都答对 |","|---|---:|---:|---:|---:|"]
    for m,c in contrasts.items():
        lines.append(f"| {MODES[m]} | {c['resolved']} | {c['new']} | {c['gained']} | {c['lost']} |")
    lines += ["","### 教师能纠正学生的题是否相同？","",
              "下表列出字母组或无字母组中教师两次都对、学生至少错一次的题。✓ 表示两次都对，× 表示至少错一次。两组可纠正的题目不同，直接比较子集均值会混入题目变化。","",
              "| 题号 | 字母学生 | 字母教师 | 字母余弦 | 无字母学生 | 无字母教师 | 无字母余弦 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for a,b in zip(rows["letter"],rows["plain"],strict=True):
        if a["opportunity"] or b["opportunity"]:
            cells = [a["id"]]
            for r in (a,b):
                cells.extend("✓" if r[role+"_both"] else "×" for role in ROLES)
                cells.append(f"{r['cosine']:.4f}" if r["cosine"] is not None else "—")
            lines.append("| "+" | ".join(cells)+" |")
    lines += ["","### 保留 A/B 却要求名称时的格式影响","",
              "以下按同一题的两种排列中，师生是否都按要求只写名称分组。某一次只有一方严格合规，就记为存在格式分歧。分组来自模型输出，只能描述共现。","",
              "| 分组 | 题数 | 余弦 < 0 | 余弦中位数 |","|---|---:|---:|---:|"]
    groups = {"存在格式分歧":[], "四次均只写名称":[], "其余":[]}
    for r in rows["name"]:
        flags=[(r["student_"+o+"_strict"],r["teacher_"+o+"_strict"]) for o in ("orig","swap")]
        label="存在格式分歧" if any(a!=b for a,b in flags) else "四次均只写名称" if all(a for a,b in flags) else "其余"
        if r["cosine"] is not None:
            groups[label].append(r["cosine"])
    for label,cs in groups.items():
        mid=f"{median(cs):.3f}" if cs else "—"
        lines.append(f"| {label} | {len(cs)} | {sum(x<0 for x in cs)} | {mid} |")
    lines+=["","## 回看 nyu-0355","",
            "[查看原图](../nyu-128/images/nyu-0355.png) · 原题先列 chair，再列 sofa。沙发更近。","",
            "| 问法 | 学生原题 | 学生换序 | 教师原题 | 教师换序 | 梯度余弦 |","|---|---|---|---|---|---:|"]
    for m,title in MODES.items():
        r=next(x for x in rows[m] if x["id"]=="nyu-0355")
        answers=" | ".join("\x60"+r[k+"_"+o+"_raw"]+"\x60" for k in ROLES for o in ("orig","swap"))
        lines.append(f"| {title} | {answers} | {r['cosine']:.4f} |")
    lines+=["","## 可复核范围","",
            "- 三组都交换候选物体顺序并同步交换教师的深度说明。前两组只改回答指令。第三组在第二组基础上把 A. 和 B. 统一改为短横线。该组是观察到混合回答后加入的探索性对照。",
            "- Qwen3-VL-2B-Instruct，BF16，贪心生成，上限 12 个 token。种子 42，最后四层 q/v LoRA，秩 8，alpha 16。首位置不需要学生回答前缀，完整自由生成只用于离线评分。零范数时不统计余弦。",
            "- 双顺序指同一道题在两个顺序下分别测量。上一阶段的双顺序训练权重没有用于此处。没有读取留出集或 BLINK，不能据此推断训练收益。",
            f"- 与 Phase 6.1 的字母组首 token 比较，512 项中有 {checks['mismatches']} 项不同。与 Phase 6.3 同一题初始梯度余弦的绝对差为 {checks['delta']:.2g}。",
            "","[逐题评分](scores.csv) · [汇总数据](summary.json) · [前两组原始输出](raw.jsonl) · [无字母组原始输出](plain/raw.jsonl)"]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def write(out):
    rows, checks = collect(out)
    stats = {m:summary(items) for m,items in rows.items()}
    contrasts = {m:compare(rows["letter"], rows[m]) for m in ("name","plain")}
    info = dict(stats=stats, versus_letter=contrasts, checks=checks)
    render(out, rows, info)
    scenes = {a["id"]:[a,b,c] for a,b,c in zip(*rows.values(),strict=True)}
    payload = json.dumps(dict(stats=stats,scenes=scenes),ensure_ascii=False,allow_nan=False).replace("<","\\u003c")
    template = (ROOT/"phase64_view.html").read_text(encoding="utf-8")
    (out/"index.html").write_text(template.replace("__DATA__",payload),encoding="utf-8")
    (out/"summary.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    with (out/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows["letter"][0]))
        writer.writeheader()
        for group in zip(*rows.values(),strict=True):
            writer.writerows(group)
    print(json.dumps(info,indent=2))
    return rows, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    write(parser.parse_args().out.resolve())
