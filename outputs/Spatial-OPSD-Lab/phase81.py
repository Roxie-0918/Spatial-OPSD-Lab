"""Phases 8.1 and 8.2: matched choice margins and logged training signals. CPU only."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

LAB = Path(__file__).resolve().parent
SOURCE = LAB / "runs/phase68-01"
DEST = LAB / "runs/phase81-01"
ARMS = ("base", "ordinary", "pcgrad")
EPS = 1e-10


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def prob(row, external):
    if external:
        sign = 1 if row["gold"] == "A" else -1
        margin = sign * (float(row["logp_A"]) - float(row["logp_B"]))
        return 1 / (1 + math.exp(-margin))
    return float(row["p_gold"])


def matched(rows, external=False):
    """One record per problem and order. Do not assume identical CSV ordering."""
    groups = {}
    for r in rows:
        k = (r["group"], r["id"], "BA" if r["group"] == "blink_ba" else "AB") if external else (
            r["split"], r["id"], r["order"])
        arms = groups.setdefault(k, {})
        check(r["arm"] in ARMS and r["arm"] not in arms, f"Duplicate or invalid arm {k}")
        arms[r["arm"]] = r
    output = []
    for (split, sid, order), arms in sorted(groups.items()):
        check(len(arms) == 3, f"Missing arm {sid}")
        b = arms["base"]
        a, z = ("A", "B") if external else (b["A"], b["B"])
        gold = b["gold"]
        check(gold in (a, z) and a != z, f"Invalid options {sid}")
        d = dict(split=split, id=sid, order=order, A=a, B=z, gold=gold)
        if not external:
            d["teacher"] = float(b["teacher_p_gold"])
            check(0 <= d["teacher"] <= 1, f"Teacher probability {sid}")
        for arm in ARMS:
            r = arms[arm]
            check(r["gold"] == gold, f"Changed label {sid}")
            if not external:
                check((a, z) == (r["A"], r["B"]) and float(r["teacher_p_gold"]) == d["teacher"],
                      f"Changed prompt or teacher {sid}")
                d[arm+"_kl"] = float(r["kl"])
                check(math.isfinite(d[arm+"_kl"]), f"Invalid KL {sid}")
            choice = r["choice" if external else "predicted"]
            p = prob(r, external)
            check(0 < p < 1 and choice in (a, z), f"Invalid score {sid}")
            tie = r["tie"] in ("True", "1")
            check(tie == (p == .5), f"Bad tie flag {sid}")
            d[arm] = p
            d[arm+"_choice"] = choice
            d[arm+"_correct"] = int(choice == gold)
            d[arm+"_tie"] = int(tie)
            d[arm+"_margin_pp"] = 100*(p-.5)
            if arm != "base":
                d[arm+"_delta_pp"] = 100*(p-d["base"])
        output.append(d)
    return output


def load(src):
    internal = matched(csv_rows(src/"scores.csv"))
    external = matched(csv_rows(src/"external/scores.csv"), True)
    by = {(r["id"], r["order"]): r for r in internal}
    check(len(by) == len(internal) == 320, "Expected 320 distinct orders")
    for split, n in (("train",128), ("dev",32)):
        ids = {r["id"] for r in internal if r["split"] == split}
        check(len(ids) == n, f"Scene count {split}")
        for sid in ids:
            r, s = by[sid,"orig"], by[sid,"swap"]
            check(r["split"] == s["split"] and (r["A"],r["B"],r["gold"]) == (s["B"],s["A"],s["gold"]),
                  f"Invalid swap {sid}")
    sets = {g:{r["id"]:r["gold"] for r in external if r["split"] == g}
            for g in ("nyu","blink","blink_ba")}
    check(len(external)==264 and len(sets["nyu"])==16 and len(sets["blink"])==124 and
          sets["blink"] == sets["blink_ba"] and not set(sets["nyu"]).intersection(k for k,o in by),
          "External IDs or labels do not match")
    schedule = read(src/"schedule.json")
    pool = set(schedule)
    stable = {sid for sid in pool if all(by[sid,o]["teacher"] > .5 for o in ("orig","swap"))
              and any(not by[sid,o]["base_correct"] for o in ("orig","swap"))}
    check(stable == set(read(src/"summary.json")["stable_ids"]), "Teacher opportunity mismatch")
    check(len(schedule)==128 and len(pool)==24, "Unexpected schedule")
    for r in internal:
        r["selected"] = int(r["id"] in pool)
        r["opportunity"] = int(r["id"] in stable)
    return internal, external, by, schedule


def signals(src, by, schedule):
    """Match logged on-policy answers to fixed baseline buckets. No inference or updates."""
    records = []
    for arm in ARMS[1:]:
        pairs, roll, steps = [read(src/arm/(k+".json")) for k in ("pairs","rollouts","steps")]
        check((len(pairs),len(roll),len(steps)) == (128,256,32), "Incomplete training logs")
        for i, step in enumerate(steps):
            batch = roll[8*i:8*i+8]
            check(step["step"] == i+1 and sum(len(x["response_ids"]) for x in batch)==step["tokens"],
                  "Invalid batch or denominator")
            loss = 0.
            for j, x in enumerate(batch):
                ix = i*4+j//2
                pair, sid = pairs[ix], schedule[ix]
                order, col = (("orig","a"),("swap","b"))[j%2]
                check((x["step"],pair["step"],x["id"],pair["id"],x["order"]) ==
                      (i+1,i+1,sid,sid,order), "Unmatched training pair")
                r = by[sid,order]
                check(r["split"] == "train" and r["selected"], "Unexpected training scene")
                n = len(x["response_ids"])
                part = n*x["mean_token_kl"]/step["tokens"]
                loss += part
                norm, align = pair["norm_"+col], pair["step_"+col]
                check(norm>0 and -1 <= align <= 1 and n>0, "Invalid gradient")
                records.append(dict(arm=arm,step=i+1,id=sid,order=order,base_correct=r["base_correct"],
                                    opportunity=r["opportunity"],text=x["text"],tokens=n,first_kl=x["first_kl"],
                                    loss_contribution=part,grad_norm=norm,alignment=align,
                                    linear_drop=norm*align*step["update_norm"]))
            check(math.isclose(loss,step["loss"],abs_tol=1e-6), "Training KL mismatch")
    return records


def compare(group, arm):
    ds = [r[arm]-r["base"] for r in group]
    up, down = sum(x>EPS for x in ds), sum(x < -EPS for x in ds)
    result = dict(n=len(group),scenes=len({r["id"] for r in group}),up=up,down=down,
                  flat=len(group)-up-down,base_mean=mean(r["base"] for r in group),
                  mean_p=mean(r[arm] for r in group),delta_pp=100*mean(ds),
                  fixed=sum(r[arm+"_correct"] and not r["base_correct"] for r in group),
                  lost=sum(r["base_correct"] and not r[arm+"_correct"] for r in group),
                  ties=sum(r[arm+"_tie"] for r in group),
                  crossed=sum((r["base"]-.5)*(r[arm]-.5)<0 for r in group))
    if "teacher" in group[0]:
        result["kl_drop_sum"] = math.fsum(r["base_kl"]-r[arm+"_kl"] for r in group)
        result["teacher_right"] = sum(r["teacher"]>.5 for r in group)
    return result


def analyze(internal, external, records):
    buckets = {}
    for split in ("train","dev","nyu","blink","blink_ba"):
        for correct in (0,1):
            buckets[split+("_right" if correct else "_wrong")] = [
                r for r in internal+external if r["split"]==split and r["base_correct"]==correct]
    buckets["selected_wrong"] = [r for r in internal if r["selected"] and not r["base_correct"]]
    stats = {k:{a:compare(g,a) for a in ARMS[1:]} for k,g in buckets.items()}
    training = {}
    for arm in ARMS[1:]:
        rr = [r for r in records if r["arm"]==arm]
        total = math.fsum(r["loss_contribution"] for r in rr)
        training[arm] = {}
        for label, correct in (("wrong",0),("right",1)):
            g = [r for r in rr if r["base_correct"]==correct]
            training[arm][label] = dict(n=len(g),positive=sum(r["alignment"]>0 for r in g),
                mean_norm=mean(r["grad_norm"] for r in g),mean_first_kl=mean(r["first_kl"] for r in g),
                loss_fraction=math.fsum(r["loss_contribution"] for r in g)/total,
                mean_linear_drop=mean(r["linear_drop"] for r in g))
    return dict(choices=stats,training=training)



NAMES = {"ordinary":"普通蒸馏", "pcgrad":"PCGrad"}
GROUPS = {"selected_wrong":"入选训练场景", "train_wrong":"全部训练场景", "dev_wrong":"开发集",
          "nyu_wrong":"NYU 留出集", "blink_wrong":"BLINK 原顺序", "blink_ba_wrong":"BLINK 换显示顺序"}


def summary(stats):
    scores = stats["choices"]
    ok, err = [scores["dev_"+s]["pcgrad"] for s in ("right","wrong")]
    saved = ok["kl_drop_sum"] + err["kl_drop_sum"]
    share = f'{ok["kl_drop_sum"]/saved:.1%}' if saved > 0 else "无净下降"
    lines = [
        "# Phase 8.1–8.2　平均 KL 下降，原来的错题改善了吗？", "",
        "[错题对照页](index.html) · [NYU 逐题数据](choices.csv) · [外部评估](external.csv) · "
        "[训练信号](signals.csv) · [汇总](summary.json)", "",
        "## 1　开发集的改善来自哪里？", "",
        f'按基座回答分组。PCGrad 相对基座的首位置全词表反向 KL 净降幅中，原来答对的排列贡献了 **{share}**。'
        f'原来答错的 {err["n"]} 个排列来自 {err["scenes"]} 个场景，其中教师的首选正确 {err["teacher_right"]} 次。', "",
        "| 训练前 | 方法 | 排列数 | 首位置 KL 净降幅之和 | 正确选项平均概率 | 改对 / 改错 |",
        "|---|---|---:|---:|---:|---:|"]
    for arm, name in NAMES.items():
        for group, label in (("dev_right","对"), ("dev_wrong","错")):
            s = scores[group][arm]
            lines.append(f'| {label} | {name} | {s["n"]} | {s["kl_drop_sum"]:+.6f} | '
                         f'{s["base_mean"]:.2%} → {s["mean_p"]:.2%} | {s["fixed"]} / {s["lost"]} |')
    lines += ["", "降幅按每条记录的基座 KL 减去训练后 KL 再求和。正负变化可抵消。该比例描述开发集上的分布变化，不能解释为训练损失占比。", "",
        "## 2　只跟踪训练前答错的排列", "",
        "| 范围 | 方法 | 场景 / 排列 | 概率上升 / 持平 / 下降 | 平均变化（百分点） | 训练后平局 | 改对 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for group, label in GROUPS.items():
        for arm, name in NAMES.items():
            s = scores[group][arm]
            lines.append(f'| {label} | {name} | {s["scenes"]} / {s["n"]} | {s["up"]} / {s["flat"]} / {s["down"]} | '
                         f'{s["delta_pp"]:+.3f} | {s["ties"]} | {s["fixed"]} |')
    lines += ["", "同一图片出两种排列，不能当成两个独立场景。入选训练场景是训练集的子集。BLINK 只调换文字显示顺序，A、B 的含义不变。留出集和 BLINK 仅作描述，不用于挑选方案。", "",
        "概率为首位置 P(正确字母) / [P(A)+P(B)]。与 50% 的差用百分点表示，正数偏向正确项，负数偏向错误项。等于 50% 算平局。"
        "改对、改错以完整生成解析为准。绝对概率差不超过 1e-10 记持平，持平只描述记录精度下的结果。", "",
        "## 3　训练中，原来答错的排列有多强的信号？", "",
        "| 方法 | 基座 | 重复出现次数 | 平均首位置 KL | 平均原始梯度范数 | 各步损失合计占比 | 一阶预计有利次数 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for arm, name in NAMES.items():
        for key, label in (("wrong","错"), ("right","对")):
            s = stats["training"][arm][key]
            lines.append(f'| {name} | {label} | {s["n"]} | {s["mean_first_kl"]:.4f} | {s["mean_norm"]:.4f} | '
                         f'{s["loss_fraction"]:.1%} | {s["positive"]}/{s["n"]} |')
    lines += ["", "基座对错只在训练结束后标记，分组固定。24 个场景重复出现，共 32 步，每步有 4 个场景、8 条回答。41 次错题曝光来自 7 个场景的 8 个排列，不能解释为训练时答错了 41 次。", "",
        "每条回答的损失贡献为有效 token 的 KL 总和除以该步所有回答的有效 token 数，按步核对损失后合计。原始梯度为投影前针对这份贡献的 LoRA 梯度。"
        "一阶预计有利表示梯度与更新前参数减更新后参数的内积为正。只近似判断该次回答的蒸馏损失方向，不能直接推出正确选项概率上升。", "",
        "PCGrad 组原错题的原始梯度平均范数高于原对题，但原错题的一阶有利次数少于普通组。题内冲突减少不保证最终纠错。"
        "本次只有单种子，两组后续生成轨迹也可能不同，不能断言 PCGrad 普遍有害。", "",
        "## 如何复核", "", "在项目目录运行 `python -B phase81.py --check`。脚本从 Phase 6.8 的评分表和训练日志重新生成并比对所有输出。无需 GPU。"]
    return "\n".join(lines)+"\n"


def dashboard(rows, stats):
    from html import escape
    template = (LAB/"phase81_view.html").read_text(encoding="utf-8")
    groups = [("开发集", lambda r:r["split"]=="dev"),
              ("参加训练的场景", lambda r:r["selected"]),
              ("训练集中未入选的场景", lambda r:r["split"]=="train" and not r["selected"])]
    tables = []
    for i,(title, include) in enumerate(groups):
        data = [r for r in rows if include(r) and not r["base_correct"]]
        lines = [f'<details {"open" if i<2 else ""}><summary>{title} · {len({r["id"] for r in data})} 个场景 / {len(data)} 个错题排列</summary>',
                 '<div class="wrap"><table><thead><tr><th>题号 · 顺序</th><th>正确物体</th><th>教师</th><th>训练前</th>'
                 '<th>普通蒸馏</th><th>PCGrad</th><th>PCGrad 相对训练前</th><th>PCGrad 距平局</th><th>实际选了</th></tr></thead><tbody>']
        for r in data:
            d = r["pcgrad_delta_pp"]
            color = "up" if d>EPS*100 else "down" if d < -EPS*100 else "flat"
            order = "原题" if r["order"]=="orig" else "换序"
            gap = r["pcgrad_margin_pp"]
            desc = "平局" if r["pcgrad_tie"] else f'{"差" if gap<0 else "超"} {abs(gap):.2f}'
            lines.append(f'<tr><td>{escape(r["id"])} · {order}</td><td>{escape(r["gold"])}</td>'
                         + "".join(f'<td>{r[k]:.2%}</td>' for k in ("teacher",*ARMS))
                         + f'<td class="{color}">{d:+.2f}</td><td>{desc}</td><td>{escape(r["pcgrad_choice"])}</td></tr>')
        tables.append("".join(lines)+'</tbody></table></div></details>')
    err = stats["choices"]["dev_wrong"]["pcgrad"]
    ok = stats["choices"]["dev_right"]["pcgrad"]
    net = ok["kl_drop_sum"] + err["kl_drop_sum"]
    share = ok["kl_drop_sum"]/net if net>0 else float("nan")
    return (template.replace("{{tables}}","\n".join(tables)).replace("{{share}}",f"{share:.1%}")
            .replace("{{delta}}",f'{err["delta_pp"]:+.2f}').replace("{{fix}}",f'{err["fixed"]}/{err["n"]}'))


def generate():
    import io
    internal, external, by, schedule = load(SOURCE)
    records = signals(SOURCE, by, schedule)
    stats = analyze(internal, external, records)
    files = {"summary.json":json.dumps(stats,indent=2,ensure_ascii=False,allow_nan=False)+"\n",
             "report.md":summary(stats), "index.html":dashboard(internal,stats)}
    for name, rows in (("choices",internal),("external",external),("signals",records)):
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        files[name+".csv"] = "\ufeff"+buf.getvalue()
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Verify existing reports without writing")
    args = parser.parse_args()
    outputs = generate()
    if not args.check:
        DEST.mkdir(parents=True,exist_ok=True)
    for name, data in outputs.items():
        path = DEST/name
        if args.check:
            check(path.read_text(encoding="utf-8")==data,"Mismatch: "+name)
        else:
            path.write_bytes(data.encode("utf-8"))
    print("Verified" if args.check else "Wrote",len(outputs),"files in",DEST.name)
