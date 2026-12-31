"""Re-score unambiguous final option letters without changing any generations."""
import argparse
import csv
from pathlib import Path

from evaluate_teacher_generation import ANSWER_LINE, MODES, summarize, write_csv
from run import dump


def parse_final_option(response):
    explicit = ANSWER_LINE.findall(response)
    if explicit:
        return (explicit[0].upper(), "labelled") if len(explicit) == 1 else ("", "ambiguous")
    lines = response.strip().splitlines()
    if lines and lines[-1].strip() in {"A", "B"}:
        return lines[-1].strip(), "bare_final_letter"
    return "", "missing"


def option_result(rows):
    stats = summarize(rows)
    for mode in MODES:
        stats[mode]["bare_final_letter"] = sum(row[mode+"_format"] == "bare_final_letter" for row in rows)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = args.run.resolve()
    with (out/"responses.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for mode in MODES:
            row[mode+"_eos"] = row[mode+"_eos"] == "True"
    strict = summarize(rows)
    for row in rows:
        for mode in MODES:
            pred, style = parse_final_option(row[mode+"_response"])
            row[mode+"_strict_pred"] = row[mode+"_pred"]
            row[mode+"_pred"] = pred
            row[mode+"_format"] = style
    stats = {"全部": option_result(rows)}
    for seed in sorted({row["seed"] for row in rows}):
        stats[f"种子 {seed}"] = option_result([row for row in rows if row["seed"] == seed])
    write_csv(out/"option-rescored.csv", rows)
    dump(out/"option-rescored.json", dict(strict=strict, options=stats))

    labels = {"original": "原图", "relevant": "圈相关物体", "distractor": "圈无关物体"}
    lines = [
        "# 自由生成结果 · 区分答案格式和空间判断", "",
        "模型生成后发现，部分回答保留了清楚的最终选项，但末行只有一个 A 或 B。"
        "原报告要求 ANSWER 标签，格式不符计错。这份补充报告对三组应用同一条规则，"
        "额外接收未带标签且独占末行的 A 或 B。两份报告使用同一批已保存的回答。", "",
        "| 样本 | 图对数 | 原图整对全对 | 圈相关物体 | 圈无关物体 |",
        "|---|---:|---:|---:|---:|",
    ]
    for subset, result in stats.items():
        count = result["pairs"]
        cells = " | ".join(f"{result[m]['both_correct']}/{count}（{100*result[m]['both_correct']/count:.1f}%）" for m in MODES)
        lines.append(f"| {subset} | {count} | {cells} |")
    lines += ["", "## 两种口径", "",
              "| 组别 | 严格格式整对全对 | 最终选项整对全对 | 末行只有字母 | 仍无法解析 |",
              "|---|---:|---:|---:|---:|"]
    for mode in MODES:
        r = stats["全部"][mode]
        lines.append(f"| {labels[mode]} | {strict[mode]['both_correct']} | {r['both_correct']} | "
                     f"{r['bare_final_letter']} | {r['unparsed']} |")
    lines += ["", "## 同图对的比较", ""]
    for reference in ("original", "distractor"):
        r = stats["全部"]["relevant_minus_"+reference]
        lo, hi = r["ci95"]
        lines.append(f"- 相对{labels[reference]}提高 {100*r['delta']:.1f} 个百分点。"
                     f"成对重采样 95% 区间 [{100*lo:+.1f}, {100*hi:+.1f}]。"
                     f"纠正 {r['pair_rescues']} 对，带错 {r['pair_harms']} 对。")
    lines += ["", "补充评分规则来自对本次回答格式的检查。区间按图对重采样。实验覆盖 32 对合成左右题。", "",
              "[严格格式报告](report.md) · [逐题对照](option-rescored.csv) · [汇总](option-rescored.json)", ""]
    report = out/"option-rescored.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
