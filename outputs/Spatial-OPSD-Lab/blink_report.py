"""Compare BLINK Relative_Depth validation predictions across option display orders."""
import argparse
import csv
import json
import math
from pathlib import Path

from blink_depth import ROOT, SOURCE, SHA256, SUFFIX, parse, parse_strict, reverse_lines


def load(folder, reverse):
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if (info["sha256"], info["reverse_lines"], info["suffix"]) != (SHA256, reverse, SUFFIX):
        raise ValueError("Unexpected data or prompt settings")
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 124 or len({r["idx"] for r in rows}) != 124:
        raise ValueError("Full validation runs required")
    for r in rows:
        for m in ("rgb","gray"):
            raw = r[m+"_raw"]
            if parse(raw) != r[m+"_choice"] or parse_strict(raw) != r[m+"_strict"]:
                raise ValueError(f"Invalid choice at {r['idx']}")
    return info, rows


def build(folder, other):
    info, ab = load(folder, False)
    second, ba = load(other, True)
    if any(info[k] != second[k] for k in ("model","dtype","max_new_tokens","do_sample")):
        raise ValueError("Models or decoding settings differ")
    pairs = list(zip(ab,ba,strict=True))
    for r,s in pairs:
        if (r["idx"],r["gold"]) != (s["idx"],s["gold"]):
            raise ValueError("Examples differ")
        if reverse_lines(r["prompt"].removesuffix(SUFFIX)) + SUFFIX != s["prompt"]:
            raise ValueError("Unexpected prompt difference")
        image = Path("images") / (r["idx"]+".jpg")
        if (folder/image).read_bytes() != (other/image).read_bytes():
            raise ValueError("Images differ")

    def ok(r):
        return r["rgb_choice"] == r["gold"]

    changed = [(x,y) for x,y in pairs if x["rgb_choice"] != y["rgb_choice"]]
    both = sum(ok(x) and ok(y) for x,y in pairs)
    lost = sum(ok(x) and not ok(y) for x,y in pairs)
    fixed = sum(not ok(x) and ok(y) for x,y in pairs)
    lines = ["# BLINK 相对深度 · 训练前基线", "",
             f"本机 {Path(info['model']).name} · {info['gpu']} · 124 道验证题 · 仅推理",
             "", "每张图上有两个标记点。问题是哪个点更靠近相机。B 先列出时只调整文字的行序，图上标记和正确字母保持不变。灰图移除了全部场景和标记，保留图片尺寸和文字。", "",
             "| 条件 | 答对 | 准确率 | 选 A | 选 B | 未解析 | 正解为 A 时答对 | 正解为 B 时答对 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,rows in (("原顺序",ab),("B 先列出",ba)):
        for label,m in (("原图","rgb"),("灰图","gray")):
            choices = [r[m+"_choice"] for r in rows]
            hits = sum(r[m+"_choice"]==r["gold"] for r in rows)
            stats = []
            for c in "AB":
                group = [r for r in rows if r["gold"] == c]
                stats.append(f'{sum(r[m+"_choice"]==c for r in group)}/{len(group)}')
            lines.append(f"| {name} · {label} | {hits}/124 | {hits/124:.2%} | {choices.count('A')} | {choices.count('B')} | {choices.count('')} | {stats[0]} | {stats[1]} |")
    lines += ["", f"同一张图换行序后，{len(changed)} 题改变了答案，其中 {lost} 题由对变错，{fixed} 题由错变对。两种行序都答对 {both}/124（{both/124:.2%}）。",
              "", "## 读一题", ""]
    if changed:
        x,y = changed[0]
        lines += [f"![{x['idx']}](images/{x['idx']}.jpg)", "",
                  f"第 {x['idx'].split('_')[-1]} 题的正解为 {x['gold']}。原图原顺序输出 `{x['rgb_raw']}`，B 先列出时输出 `{y['rgb_raw']}`。", ""]
    strict = sum(r["rgb_strict"] == r["gold"] for r in ab)
    missing = sum(not r["rgb_strict"] for r in ab)
    agree = sum(r[m+"_forced"] == r[m+"_choice"] for r in ab+ba for m in ("rgb","gray"))
    lines += ["## 评分与复核", "",
              f"- 取自 [BLINK 官方验证集]({SOURCE})。只评 Relative_Depth，未使用其他子任务、隐藏测试集或 NYU 留出题。",
              f"- 保留官方题面，另加 `{SUFFIX.strip()}`。本地贪心生成，最多 12 个 token。分数仅对应本协议，不与官方总榜直接比较。",
              f"- 最初只解析字母或括号字母，原图原顺序得 {strict}/124，漏解析 {missing} 题。检查原始输出后，统一接收完整选项（如 A is closer）和带一致字母的完整选项。歧义或未解析算错。保留两套结果。",
              f"- 两种行序和两种视图共 {len(pairs)*4} 个结果中，自由生成解析与首位置 A/B 强制二选一一致 {agree} 次。这些重复条件不能算成独立样本。",
              "- 灰图下首 token 可能是左括号。CSV 中的 delta_vis_gold 只比较正确字母本身在首位置的原图与灰图对数概率，可能混入格式差异。下面改用 A/B 内部归一化作辅助观察，不能解读为完整词表概率。", "",
              "## 全部样本（换序后改变答案的题排在前面）", "",
              "| 图 | 正解 | 原顺序 | B 先列出 | 灰图原顺序 | 原顺序 P(正确字母 ∣ A/B) | B 先列出 P(正确字母 ∣ A/B) |",
              "|---|---|---|---|---|---:|---:|"]
    def conditional(r):
        a,b = float(r["rgb_logp_A"]),float(r["rgb_logp_B"])
        return 1/(1+math.exp((b-a) if r["gold"]=="A" else (a-b)))
    for x,y in sorted(pairs,key=lambda p:p[0]["rgb_choice"]==p[1]["rgb_choice"]):
        k=x["idx"]
        lines.append(f"| [{k.split('_')[-1]}](images/{k}.jpg) | {x['gold']} | {x['rgb_choice']} | {y['rgb_choice']} | {x['gray_choice']} | {conditional(x):.2%} | {conditional(y):.2%} |")
    (folder/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original",type=Path,default=ROOT/"runs/blink-depth-val")
    parser.add_argument("--reversed",type=Path,default=ROOT/"runs/blink-depth-ba")
    args=parser.parse_args()
    build(args.original,args.reversed)
