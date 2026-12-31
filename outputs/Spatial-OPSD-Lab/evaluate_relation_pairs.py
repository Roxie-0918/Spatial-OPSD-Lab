"""Evaluate both spatial relation choices for every horizontal and vertical pair."""
import argparse
import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

from compare_relations import RELATION_PAIRS
from run import ROOT, dump
from scenes import prompt
from sequence_probe import OPTION_ONLY, SHORT_RESPONSE, build_inputs, extend_inputs

PREFIXES = {"x": "The {target} square is to the", "y": "The {target} square is"}
SPLITS = ("baseline", "holdout")


def load_pairs(splits):
    pairs = defaultdict(list)
    for split in splits:
        dataset = ROOT / "runs" / split
        examples = json.loads((dataset / "samples.json").read_text(encoding="utf-8"))
        for sample in examples:
            if sample["task"] in RELATION_PAIRS:
                pairs[split, sample["pair"]].append(sample)
    for (split, pair_id), pair in pairs.items():
        if len(pair) != 2 or {s["gold"] for s in pair} != {"A", "B"}:
            raise ValueError(f"Invalid pair: {split}/{pair_id}")
    return pairs


def score_choices(model, processor, image, text, prefix, candidate_ids):
    inputs = build_inputs(processor, model.device, image, text)
    batch = extend_inputs(inputs, prefix)
    logits = model(**batch, logits_to_keep=1, use_cache=False).logits[0, -1].float()
    return logits.log_softmax(dim=-1)[candidate_ids].tolist()


def summarize(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["split"], row["pair"]].append(row)
    both_correct = sum(sum(row["pred"] == row["gold"] for row in pair) == 2 for pair in pairs.values())
    neither_correct = sum(all(row["pred"] != row["gold"] for row in pair) for pair in pairs.values())
    flips = sum(pair[0]["pred"] != pair[1]["pred"] for pair in pairs.values())
    gray_disagreement = [row for row in rows if row["gray_pred"] != row["gold"]]
    return dict(
        questions=len(rows), pairs=len(pairs), correct=sum(row["pred"] == row["gold"] for row in rows),
        both_correct=both_correct, one_correct=len(pairs)-both_correct-neither_correct,
        neither_correct=neither_correct, flips=flips,
        gray_correct=sum(row["gray_pred"] == row["gold"] for row in rows),
        gray_disagreement_questions=len(gray_disagreement),
        image_corrects_gray=sum(row["pred"] == row["gold"] for row in gray_disagreement),
    )


def write_summary(path, stats):
    def fraction(a, b):
        return f"{a}/{b}（{100*a/b:.1f}%）"

    lines = [
        "# Phase 3 · 位置交换对照", "",
        "在同一个问题和固定句子前缀下，两张原图与同一张灰图都给两个方向词打分。"
        "左右题使用 “The [颜色] square is to the”，上下题使用 “The [颜色] square is”。"
        "前缀仅根据任务和题面构造。方向词以全词表 log p 比大小。", "",
        "| 样本 | 原图单题正确 | 整对全对 | 只对一张 | 两张均错 | 方向翻转 | 原图纠正灰图错误 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, result in stats.items():
        n = result["pairs"]
        lines.append(
            f"| {group} | {fraction(result['correct'], result['questions'])} | "
            f"{fraction(result['both_correct'], n)} | {result['one_correct']} | "
            f"{result['neither_correct']} | {fraction(result['flips'], n)} | "
            f"{fraction(result['image_corrects_gray'], result['gray_disagreement_questions'])} |"
        )
    lines += [
        "", "灰图在同一对题上使用完全相同的输入，标签相反，所以二选一单题得分恒为 50%，整对全对率恒为 0%。"
        "方向翻转也可能两张都答错，因此以整对全对率为主要指标。原图纠正灰图错误只在灰图答错的图片上统计。", "",
        "两批都是已有的合成二维场景，难度构成不同。结果对应固定前缀下的两个候选方向词。"
        "早先的逐 token 生成实验提供少量案例，后续要检验的仍包括自然生成、距离推理与真实图像。", "",
        "[逐题 CSV](scores.csv) · [统计与实验配置](summary.json)",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", choices=SPLITS, nargs="+", default=list(SPLITS))
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("Choose each split at most once")
    pairs = load_pairs(args.splits)
    out = (args.out or ROOT/"runs"/time.strftime("relation-pairs-%Y%m%d-%H%M%S")).resolve()
    if out.exists():
        parser.error(f"Output directory already exists: {out}")

    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model_path = args.model.resolve(strict=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tokenizer = processor.tokenizer
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    candidate_ids = {}
    for task, words in RELATION_PAIRS.items():
        ids = [tokenizer.encode(word, add_special_tokens=False) for word in words]
        if any(len(token_ids) != 1 for token_ids in ids):
            raise ValueError(f"Each candidate for {task} must be a single token")
        candidate_ids[task] = [token_ids[0] for token_ids in ids]

    print(f"{model_path.name}: {len(pairs)} pairs", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    rows = []
    start = time.perf_counter()
    with torch.inference_mode():
        for number, ((split, pair_id), pair) in enumerate(pairs.items(), start=1):
            first, second = pair
            task = first["task"]
            candidates = [word.strip() for word in RELATION_PAIRS[task]]
            text = prompt(first, "normal")[0].removesuffix(OPTION_ONLY) + SHORT_RESPONSE
            if prompt(second, "normal") != prompt(first, "normal") or second["target"] != first["target"]:
                raise ValueError(f"Different prompts within {split}/{pair_id}")
            prefix_text = PREFIXES[task].format(target=first["target"])
            prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
            prefix = torch.tensor([prefix_ids], device=model.device)
            folder = ROOT/"runs"/split/"images"
            with Image.open(folder/"gray.png") as image:
                gray_a, gray_b = score_choices(model, processor, image.convert("RGB"), text, prefix, candidate_ids[task])
            gray_pred = candidates[int(gray_b > gray_a)]
            for sample in pair:
                with Image.open(folder/(sample["id"]+".png")) as image:
                    logp_a, logp_b = score_choices(model, processor, image.convert("RGB"), text, prefix, candidate_ids[task])
                gold = sample["options"]["AB".index(sample["gold"])].lower()
                if gold not in candidates:
                    raise ValueError(f"Invalid direction for {split}/{sample['id']}")
                rows.append(dict(
                    split=split, pair=pair_id, id=sample["id"], task=task, level=sample["level"], prefix=prefix_text,
                    gold=gold, pred=candidates[int(logp_b > logp_a)], gray_pred=gray_pred,
                    candidate_1=candidates[0], candidate_2=candidates[1],
                    normal_logp_1=logp_a, normal_logp_2=logp_b,
                    gray_logp_1=gray_a, gray_logp_2=gray_b,
                    normal_candidate_mass=math.exp(logp_a)+math.exp(logp_b),
                ))
            if number % 16 == 0:
                print(f"{number}/{len(pairs)} pairs", flush=True)
    stats = {"全部": summarize(rows)}
    for split in args.splits:
        selected = [row for row in rows if row["split"] == split]
        label = {"baseline": "基础集", "holdout": "困难集"}[split]
        stats[label] = summarize(selected)
        for task, title in (("x", "左右"), ("y", "上下")):
            stats[f"{label} · {title}"] = summarize([row for row in selected if row["task"] == task])
    out.mkdir(parents=True, exist_ok=False)
    with (out/"scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(out/"summary.json", dict(
        model=model_path.name, gpu=torch.cuda.get_device_name(), dtype=str(dtype), torch=torch.__version__,
        transformers=transformers.__version__, seconds=time.perf_counter()-start, candidate_ids=candidate_ids,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), groups=stats,
    ))
    write_summary(out/"report.md", stats)
    print(out/"report.md")


if __name__ == "__main__":
    main()
