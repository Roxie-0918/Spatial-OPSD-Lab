"""Screen visual hints as teacher inputs on new paired spatial scenes."""
import argparse
import hashlib
import math
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from compare_relations import RELATION_PAIRS
from evaluate_relation_pairs import PREFIXES, score_choices
from run import ROOT, dump
from scenes import prompt, render, samples
from sequence_probe import OPTION_ONLY, SHORT_RESPONSE, write_csv

MODES = ("original", "relevant", "distractor")
LABELS = {"original": "原图", "relevant": "圈相关物体", "distractor": "圈无关物体"}
RADIUS = 26


def build_views(sample):
    original = render(sample)
    relevant = [sample["target"], sample["ref"]]
    irrelevant = sorted(color for color in sample["centers"] if color not in relevant)[:2]
    if len(irrelevant) != 2:
        raise ValueError(f"{sample['id']} needs at least two distractors")
    views = {"original": original}
    for mode, targets in (("relevant", relevant), ("distractor", irrelevant)):
        view = original.copy()
        draw = ImageDraw.Draw(view)
        for color in targets:
            x, y = sample["centers"][color]
            draw.ellipse((x-RADIUS, y-RADIUS, x+RADIUS, y+RADIUS), outline="#777777", width=2)
        views[mode] = view
    return views, {"original": [], "relevant": relevant, "distractor": irrelevant}


def checked_pixel_count(views):
    counts = []
    for mode in ("relevant", "distractor"):
        diff = ImageChops.difference(views["original"], views[mode]).convert("L")
        # Every changed pixel must have been white background.
        original_on_ring = views["original"].getdata()
        pixels = [(r, g, b) for (r, g, b), delta in zip(original_on_ring, diff.getdata()) if delta]
        if not pixels or any(pixel != (255, 255, 255) for pixel in pixels):
            raise ValueError("A ring overlaps an object or was not drawn")
        counts.append(len(pixels))
    if counts[0] != counts[1]:
        raise ValueError("Number of edited pixels differs between marked conditions")
    return counts[0]


def group_results(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["seed"], row["pair"]].append(row)
    if any(len(group) != 2 or len({row["gold"] for row in group}) != 2 for group in pairs.values()):
        raise ValueError("Expected two opposite answers in every pair")
    result = {"items": len(rows), "pairs": len(pairs)}
    for mode in MODES:
        outcome = [all(item[mode+"_pred"] == item["gold"] for item in group) for group in pairs.values()]
        result[mode] = {
            "correct": sum(item[mode+"_pred"] == item["gold"] for item in rows),
            "both_correct": sum(outcome),
            "_pair_outcome": outcome,
        }
    for reference in ("original", "distractor"):
        differences = [
            int(a) - int(b)
            for a, b in zip(result["relevant"]["_pair_outcome"], result[reference]["_pair_outcome"])
        ]
        rng = random.Random(2703)
        bootstrap = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(4000))
        result["relevant_minus_"+reference] = {
            "delta": statistics.mean(differences), "pair_rescues": differences.count(1),
            "pair_harms": differences.count(-1), "ci95": [bootstrap[100], bootstrap[3899]],
        }
    for mode in MODES:
        del result[mode]["_pair_outcome"]
    return result


def write_report(out, stats, examples):
    lines = [
        "# Phase 4 · 空间标记能否改善教师判断", "",
        "每幅图的题目、回答前缀和两个方向词固定。两种标记都画两个灰色圆圈，"
        "只修改白色背景，修改的像素数相同。所有数据均重新生成，保留含干扰物的困难左右与上下题。", "",
        "| 样本 | 图对数 | 原图整对全对 | 圈相关物体 | 圈无关物体 |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, result in stats.items():
        n = result["pairs"]
        counts = " | ".join(f"{result[m]['both_correct']}/{n}（{100*result[m]['both_correct']/n:.1f}%）" for m in MODES)
        lines.append(f"| {group} | {n} | {counts} |")
    lines += ["", "## 两个主要比较", ""]
    for reference in ("original", "distractor"):
        change = stats["全部"]["relevant_minus_"+reference]
        ci = " 到 ".join(f"{100*x:+.1f}" for x in change["ci95"])
        lines.append(f"- 圈相关物体相对{LABELS[reference]}改变 {100*change['delta']:+.1f} 个百分点。"
                     f"成对重采样 95% 区间为 {ci}。纠正 {change['pair_rescues']} 对，带错 {change['pair_harms']} 对。")
    lines += ["", "整对全对表示交换位置前后的两道题都答对。区间按图对重采样 4000 次。"
               "评分使用相同模型和预先固定的文本前缀，比较两个方向词在全词表上的概率。", ""]
    for label, sample, pair_rows in examples:
        lines += [f"## {label} · {sample['id']}", "",
                  "| 原图 | 圈相关物体 | 圈无关物体 |", "|---|---|---|"]
        for row in pair_rows:
            lines.append("| " + " | ".join(
                f"![{LABELS[m]}，预测 {row[m+'_pred']}](images/{row['seed']}-{row['id']}-{m}.png)"
                f"<br>正确方向 {row['gold']}，预测 {row[m+'_pred']}" for m in MODES
            ) + " |")
        lines.append("")
    lines += ["[逐题预测与方向词分数](scores.csv) · [汇总与配置](summary.json) · [合成场景记录](samples.json)", ""]
    (out/"report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261227, 20261228])
    parser.add_argument("--pairs-per-task", type=int, default=32, help="before keeping only hard scenes")
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.pairs_per_task < 4 or args.pairs_per_task % 4:
        parser.error("--pairs-per-task must be a positive multiple of four")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds")
    out = (args.out or ROOT/"runs"/time.strftime("teacher-views-%Y%m%d-%H%M%S")).resolve()
    if out.exists():
        parser.error(f"Output directory already exists: {out}")

    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_path = args.model.resolve(strict=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tokenizer = processor.tokenizer
    candidate_ids = {}
    for task, words in RELATION_PAIRS.items():
        encodings = [tokenizer.encode(word, add_special_tokens=False) for word in words]
        if any(len(encoded) != 1 for encoded in encodings):
            raise ValueError("Each tested direction word must be a single token")
        candidate_ids[task] = [encoded[0] for encoded in encodings]
    dataset = [dict(sample, seed=seed) for seed in args.seeds for sample in samples(args.pairs_per_task, seed)
               if sample["task"] in RELATION_PAIRS and sample["level"] == "hard"]
    print(f"{len(dataset)//2} pairs, {len(dataset)*len(MODES)} image conditions", flush=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    start = time.perf_counter()
    rows = []
    with torch.inference_mode():
        for number, sample in enumerate(dataset, start=1):
            views, marks = build_views(sample)
            changed_pixels = checked_pixel_count(views)
            task = sample["task"]
            names = [word.strip() for word in RELATION_PAIRS[task]]
            text = prompt(sample, "normal")[0].removesuffix(OPTION_ONLY) + SHORT_RESPONSE
            prefix_text = PREFIXES[task].format(target=sample["target"])
            prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
            prefix = torch.tensor([prefix_ids], device=model.device)
            gold = sample["options"]["AB".index(sample["gold"])].lower()
            row = dict(seed=sample["seed"], pair=sample["pair"], id=sample["id"], task=task, gold=gold,
                       prefix=prefix_text, candidate_1=names[0], candidate_2=names[1],
                       relevant_marks=",".join(marks["relevant"]), distractor_marks=",".join(marks["distractor"]),
                       changed_pixels=changed_pixels)
            for mode in MODES:
                logp_a, logp_b = score_choices(model, processor, views[mode], text, prefix, candidate_ids[task])
                row[mode+"_pred"] = names[int(logp_b > logp_a)]
                row[mode+"_logp_1"] = logp_a
                row[mode+"_logp_2"] = logp_b
                row[mode+"_candidate_mass"] = math.exp(logp_a)+math.exp(logp_b)
            rows.append(row)
            if number % 16 == 0:
                print(f"{number}/{len(dataset)} items", flush=True)
    stats = {"全部": group_results(rows)}
    for seed in args.seeds:
        stats[f"种子 {seed}"] = group_results([r for r in rows if r["seed"] == seed])
    for task, name in (("x", "左右"), ("y", "上下")):
        stats[name] = group_results([r for r in rows if r["task"] == task])

    out.mkdir(parents=True, exist_ok=False)
    (out/"images").mkdir()
    seen = defaultdict(list)
    for sample, row in zip(dataset, rows):
        seen[row["seed"], row["pair"]].append((sample, row))
    examples = []
    for label, earlier, later in (
        ("加相关标记后整对答对的例子", "original", "relevant"),
        ("加相关标记后带错的例子", "relevant", "original"),
    ):
        for group in seen.values():
            earlier_ok = all(row[earlier+"_pred"] == row["gold"] for _, row in group)
            later_ok = all(row[later+"_pred"] == row["gold"] for _, row in group)
            if not earlier_ok and later_ok:
                for sample, row in group:
                    views, _ = build_views(sample)
                    for mode in MODES:
                        views[mode].save(out/"images"/f"{row['seed']}-{row['id']}-{mode}.png")
                examples.append((label, group[0][0], [row for _, row in group]))
                break
    write_csv(out/"scores.csv", rows)
    dump(out/"samples.json", dataset)
    dump(out/"summary.json", dict(
        seeds=args.seeds, pairs_before_filter=args.pairs_per_task, model=model_path.name, dtype=str(dtype),
        torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
        elapsed_seconds=time.perf_counter()-start, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        groups=stats,
    ))
    write_report(out, stats, examples)
    print(out/"report.md")


if __name__ == "__main__":
    main()
