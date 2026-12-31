"""Check the NYU token scores against the previous generation run and build local reports."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from nyu_token_probe import MODES, ORDERS, read

NAMES = ["原顺序", "只换选项", "选项与深度说明同步换序"]
LABELS = ["原图", "灰图", "原图＋真实深度", "原图＋交换深度"]


def report(out):
    data = out.parent
    info = read(out / "run.json")
    meta = {r["id"]: r for r in read(data / "manifest.json")["examples"] if r["split"] == "train"}
    with (out / "tokens.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    ids = list(dict.fromkeys(r["id"] for r in rows))
    if len(ids) != info["examples"] or len(rows) != len(ids) * len(ORDERS):
        raise ValueError("Incomplete run")
    cases = {k: {"meta": meta[k], "orders": []} for k in ids}
    lines = ["# NYU 深度提示与首个回答 token", "",
             f"使用 {Path(info['model']).name} 在 {len(ids)} 道开发题上推理，未更新参数。每题测三种顺序，统计单位仍是场景。",
             "概率来自完整词表，A 和 B 以外的 token 也占概率。平局时表中按模型实际输出计分。",
             "", "| 顺序 | 学生答对 | 教师答对 | 改对 | 改错 | 正确字母概率升高 | KL 中位数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    matches, refs, ties = 0, [], []
    for order, title in zip(ORDERS, NAMES):
        ref = max(data.glob(f"teacher-probe-train{ORDERS[order]}-[0-9]*.json"))
        refs.append(f"[{title}](../{ref.name})")
        raw = read(ref)
        if Path(raw["model"]) != Path(info["model"]) or raw["split"] != "train":
            raise ValueError("Generation and token runs differ")
        prev = {r["id"]: r for r in raw["examples"]}
        group = [r for r in rows if r["order"] == order]
        if sorted(r["id"] for r in group) != sorted(ids):
            raise ValueError("Missing or duplicate id")
        for r in group:
            k, gold = r["id"], r["gold"]
            if prev[k]["gold"] != gold:
                raise ValueError(k)
            for name in r:
                if name.startswith("delta_") or "_p_" in name or name == "reverse_kl":
                    r[name] = float(r[name])
                    if not math.isfinite(r[name]):
                        raise ValueError(name)
            for m in MODES:
                matches += int(r[m+"_top"] == prev[k][m]["choice"])
                a,b,c = [r[m+"_p_"+v] for v in ("A","B","other")]
                if min(a,b,c) < 0 or not math.isclose(a+b+c,1.,abs_tol=1e-12):
                    raise ValueError("Invalid probability")
                if a == b:
                    ties.append(k+" / "+title+" / "+LABELS[MODES.index(m)])
            for suffix, letter in (("", r["student_token"]), ("_gold", gold)):
                for name, x, y in (("vis","plain","gray"), ("priv","privileged","plain"),
                                   ("true_wrong","privileged","wrong")):
                    logdiff = math.log(r[x+"_p_"+letter] / r[y+"_p_"+letter])
                    if not math.isclose(logdiff,r["delta_"+name+suffix],abs_tol=1e-10):
                        raise ValueError(k+" delta mismatch")
            cases[k]["orders"].append(r)
        s = [r["plain_top"] == r["gold"] for r in group]
        t = [r["privileged_top"] == r["gold"] for r in group]
        fixed = sum(not x and y for x,y in zip(s,t))
        hurt = sum(x and not y for x,y in zip(s,t))
        up = sum(r["delta_priv_gold"] > 0 for r in group)
        med = statistics.median(r["reverse_kl"] for r in group)
        lines.append(f"| {title} | {sum(s)} | {sum(t)} | {fixed} | {hurt} | {up} | {med:.6f} |")
    lines += ["", f"首 token 与此前自由生成的选项一致 {matches}/{len(rows)*4} 次。原始记录见 " + "、".join(refs) + "。",
              "A、B 等概率的条件包括 " + ("，".join(ties) or "无") + "。", "",
              "## 如何读数", "",
              "- Δvis = ln P(原图下的目标字母) − ln P(灰图下的同一字母)。",
              "- Δpriv = ln P(真实深度下的目标字母) − ln P(原图下的同一字母)。",
              "- CSV 的 delta_vis、delta_priv 跟踪学生输出，带 _gold 的列跟踪正确字母。答案只用来评分。",
              f"- Reverse KL = KL(学生 ‖ 教师)，覆盖首个回答位置的全部 {info['vocab_size']} 个词表项，单位为 nat。它衡量差异大小，不能判定教师对错。",
              "- 只换选项时，深度说明保持原顺序。同步换序时，深度说明也按新选项顺序排列。交换深度指故意调换两个物体的深度数值。", ""]
    for k in ids:
        case = cases[k]
        a,b = case["meta"]["options"]
        lines += [f"## {k}", "", f"[场景图片](../{case['meta']['image']}) · 原顺序 A 为 {a['name']}（{a['depth_m']:.3f} m），B 为 {b['name']}（{b['depth_m']:.3f} m）。",
                  "", "| 顺序 | 正解 | 学生→教师 | 原图 P(正解) | 灰图 | 真实深度 | 交换深度 | Δvis 正解 | Δpriv 正解 | KL |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for title,r in zip(NAMES, case["orders"]):
            p = " | ".join(f"{r[m+'_p_'+r['gold']]:.3%}" for m in MODES)
            lines.append(f"| {title} | {r['gold']} | {r['plain_top']} → {r['privileged_top']} | {p} | {r['delta_vis_gold']:+.4f} | {r['delta_priv_gold']:+.4f} | {r['reverse_kl']:.6g} |")
        lines.append("")
    (out/"report.md").write_text("\n".join(lines), encoding="utf-8")
    template = Path(__file__).with_name("nyu_tokens.html").read_text(encoding="utf-8")
    payload = json.dumps([cases, NAMES, dict(zip(MODES, LABELS))], ensure_ascii=False).replace("<", r"\u003c")
    (out/"index.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print("\n".join(lines[:13]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out.resolve(strict=True))
