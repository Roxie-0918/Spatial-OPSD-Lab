"""Screen the same teacher views using independently generated A/B answers."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from evaluate_teacher_views import LABELS, MODES, build_views, checked_pixel_count, group_results
from run import ROOT, dump
from scenes import prompt, render, samples
from sequence_probe import ANSWER_LINE, OPTION_ONLY, SHORT_RESPONSE, build_inputs, generate_response, write_csv

DEFAULT_SEEDS = (20261231, 20270101)
EARLIER_RUNS = ("baseline", "holdout", "phase4-teacher-views", "phase4-teacher-views-repeat")


def image_hash(image):
    return hashlib.sha256(image.tobytes()).digest()


def new_examples(seeds, pairs_per_seed):
    records = [
        dict(sample, seed=seed)
        for seed in seeds
        for sample in samples(2*pairs_per_seed, seed)
        if sample["task"] == "x" and sample["level"] == "hard"
    ]
    seen = set()
    for run in EARLIER_RUNS:
        manifest = ROOT/"runs"/run/"samples.json"
        if manifest.is_file():
            earlier = json.loads(manifest.read_text(encoding="utf-8"))
            seen.update(image_hash(render(s)) for s in earlier)
    if len(records) != 2*pairs_per_seed*len(seeds):
        raise ValueError("Unexpected sample count")
    for sample in records:
        digest = image_hash(render(sample))
        if digest in seen:
            raise ValueError(f"{sample['seed']}/{sample['id']} repeats an earlier image")
        seen.add(digest)
    return records


def parse_response(response):
    matches = ANSWER_LINE.findall(response)
    return matches[0].upper() if len(matches) == 1 else ""


def summarize(rows):
    stats = group_results(rows)
    for mode in MODES:
        stats[mode]["unparsed"] = sum(not bool(row[mode+"_pred"]) for row in rows)
        stats[mode]["reached_token_cap"] = sum(not row[mode+"_eos"] for row in rows)
    return stats


def write_report(path, stats, rows):
    lines = [
        "# Phase 4 · 自由生成下的教师输入复核", "",
        "每张图独立生成一条简短观察和一个 A/B 选项。三组使用相同的问题与选项顺序。"
        "没有续写固定观察句。两组标记各画两个灰色圆圈。", "",
        "| 样本 | 图对数 | 原图整对全对 | 圈相关物体 | 圈无关物体 |",
        "|---|---:|---:|---:|---:|",
    ]
    for subset, result in stats.items():
        n = result["pairs"]
        counts = " | ".join(f"{result[m]['both_correct']}/{n}（{100*result[m]['both_correct']/n:.1f}%）" for m in MODES)
        lines.append(f"| {subset} | {n} | {counts} |")
    lines += ["", "## 相同图对上的差值", ""]
    for reference in ("original", "distractor"):
        result = stats["全部"]["relevant_minus_"+reference]
        lo, hi = result["ci95"]
        lines.append(f"- 圈相关物体相对{LABELS[reference]}改变 {100*result['delta']:+.1f} 个百分点。"
                     f"成对重采样 95% 区间为 [{100*lo:+.1f}, {100*hi:+.1f}]。"
                     f"纠正 {result['pair_rescues']} 对，带错 {result['pair_harms']} 对。")
    lines += ["", "## 解析和停止情况", "",
              "| 输入 | 未解析答案 | 达到生成上限 |", "|---|---:|---:|"]
    for mode in MODES:
        m = stats["全部"][mode]
        lines.append(f"| {LABELS[mode]} | {m['unparsed']} | {m['reached_token_cap']} |")
    lines += [
        "", "无法找到唯一 ANSWER 行的题按错误计。连续预测两张交换位置的图，只有两张都答对才计为整对全对。"
        "实验范围为新生成的困难左右题和冻结的本地模型。", "",
    ]
    for label, earlier, later in (
        ("加入相关标记后答对", "original", "relevant"),
        ("加入相关标记后答错", "relevant", "original"),
    ):
        row = next((r for r in rows if r[earlier+"_pred"] != r["gold"] and r[later+"_pred"] == r["gold"]), None)
        if row:
            lines += [f"## {label} · {row['seed']}/{row['id']}", "",
                      f"正确选项为 **{row['gold']}**。", ""]
            head = chr(96)*3
            for mode in MODES:
                lines += [f"**{LABELS[mode]}**", "", head+"text", row[mode+"_response"], head, ""]
    lines += ["[逐题完整回答](responses.csv) · [运行配置和统计](summary.json) · [场景记录](samples.json)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--pairs-per-seed", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.pairs_per_seed < 2 or args.pairs_per_seed % 2:
        parser.error("--pairs-per-seed must be a positive even number")
    if args.max_new_tokens < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a positive generation limit and distinct seeds")
    out = (args.out or ROOT/"runs"/time.strftime("teacher-generation-%Y%m%d-%H%M%S")).resolve()
    if out.exists():
        parser.error(f"Output directory already exists: {out}")
    dataset = new_examples(args.seeds, args.pairs_per_seed)

    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_path = args.model.resolve(strict=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"{model_path.name}: {len(dataset)//2} pairs, {len(dataset)*len(MODES)} generations", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    rows = []
    start = time.perf_counter()
    with torch.inference_mode():
        for n, sample in enumerate(dataset, start=1):
            views, marks = build_views(sample)
            changed_pixels = checked_pixel_count(views)
            text = prompt(sample, "normal")[0].removesuffix(OPTION_ONLY) + SHORT_RESPONSE
            row = dict(seed=sample["seed"], pair=sample["pair"], id=sample["id"], gold=sample["gold"],
                       options=" | ".join(sample["options"]), prompt=text, changed_pixels=changed_pixels,
                       relevant_marks=",".join(marks["relevant"]), distractor_marks=",".join(marks["distractor"]))
            for mode, image in views.items():
                inputs = build_inputs(processor, model.device, image, text)
                response_ids, eos = generate_response(model, inputs, args.max_new_tokens)
                response = processor.tokenizer.decode(
                    response_ids[0].tolist(), clean_up_tokenization_spaces=False, skip_special_tokens=True
                )
                row[mode+"_pred"] = parse_response(response)
                row[mode+"_eos"] = eos
                row[mode+"_tokens"] = response_ids.shape[1]
                row[mode+"_response"] = response
            rows.append(row)
            if n == 1 or n % 8 == 0:
                print(f"{n}/{len(dataset)} items ({time.perf_counter()-start:.1f}s)", flush=True)
    stats = {"全部": summarize(rows)}
    for seed in args.seeds:
        stats[f"种子 {seed}"] = summarize([row for row in rows if row["seed"] == seed])
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"responses.csv", rows)
    dump(out/"samples.json", dataset)
    source_files = ("evaluate_teacher_generation.py", "evaluate_teacher_views.py", "sequence_probe.py", "scenes.py")
    dump(out/"summary.json", dict(
        model=model_path.name, gpu=torch.cuda.get_device_name(), dtype=str(dtype),
        torch=torch.__version__, transformers=transformers.__version__, seeds=args.seeds,
        pairs_per_seed=args.pairs_per_seed, max_new_tokens=args.max_new_tokens,
        elapsed_seconds=time.perf_counter()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        source_hashes={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_files},
        groups=stats,
    ))
    write_report(out/"report.md", stats, rows)
    print(out/"report.md")


if __name__ == "__main__":
    main()
