"""Train a small on-policy LoRA pilot and evaluate it on unseen original images."""
import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from evaluate_relation_pairs import PREFIXES, score_choices
from evaluate_teacher_generation import image_hash, new_examples
from evaluate_teacher_views import build_views
from rescore_teacher_generation import parse_final_option
from run import ROOT, dump
from scenes import prompt, render
from sequence_probe import OPTION_ONLY, SHORT_RESPONSE, build_inputs, generate_response, write_csv
from train_opsd_smoke import (
    adapter_parameters, attach_adapters, reload_adapter, reverse_kl, set_adapter_mode, token_log_distributions,
)

MAX_TOKENS = 48


def prepare_data(train_seed, test_seed, steps, test_pairs):
    training = new_examples([train_seed], 2*math.ceil(steps/2))[:2*steps]
    evaluation = new_examples([test_seed], test_pairs)
    occupied = set()
    previous = ROOT/"runs"/"phase4-free-generation"/"samples.json"
    if previous.is_file():
        occupied.update(image_hash(render(item)) for item in json.loads(previous.read_text(encoding="utf-8")))
    occupied.update(image_hash(render(item)) for item in new_examples([20270102], 2)[:2])
    for sample in training+evaluation:
        digest = image_hash(render(sample))
        if digest in occupied:
            raise ValueError(f"Duplicate image: {sample['seed']}/{sample['id']}")
        occupied.add(digest)
    for rows in (training, evaluation):
        for first, second in zip(rows[::2], rows[1::2]):
            if first["pair"] != second["pair"] or {first["gold"], second["gold"]} != {"A", "B"}:
                raise ValueError(f"Samples must be an opposite-label pair: {first['pair']}")
    return training, evaluation


def instructions(sample):
    return prompt(sample, "normal")[0].removesuffix(OPTION_ONLY)+SHORT_RESPONSE


def generate(model, tokenizer, inputs):
    rollout, eos = generate_response(model, inputs, MAX_TOKENS)
    text = tokenizer.decode(rollout[0].tolist(), skip_special_tokens=True)
    answer, style = parse_final_option(text)
    return rollout, text, answer, style, eos


def teacher_score(model, adapters, inputs, rollout):
    set_adapter_mode(adapters, False)
    with torch.no_grad():
        scores = token_log_distributions(model, inputs, rollout)
    set_adapter_mode(adapters, True)
    return scores


def rollout_pair(pair, model, processor):
    batch = []
    for sample in pair:
        views, marks = build_views(sample)
        text = instructions(sample)
        student = build_inputs(processor, model.device, views["original"], text)
        teacher = build_inputs(processor, model.device, views["relevant"], text)
        with torch.no_grad():
            rollout, text_out, choice, style, eos = generate(model, processor.tokenizer, student)
        record = dict(
            id=sample["id"], pair=sample["pair"], seed=sample["seed"], gold=sample["gold"],
            response=text_out, response_ids=rollout[0].tolist(), answer=choice, answer_format=style,
            teacher_marks=marks["relevant"], eos=eos, centers=sample["centers"], options=sample["options"],
        )
        batch.append((student, teacher, rollout, record))
    return batch


def optimize_batch(batch, model, adapters, parameters, optimizer, direction_ids, first_weights=None):
    total_tokens = sum(item[2].shape[1] for item in batch)
    if first_weights is not None and (len(first_weights)!=len(batch) or
                                      any(not math.isfinite(w) or w<=0 for w in first_weights)):
        raise ValueError("One positive first-token weight is required for each trajectory")
    denominator = total_tokens if first_weights is None else total_tokens + sum(w-1 for w in first_weights)
    grad_inputs = list(parameters.values())
    teacher_anchor = None
    optimizer.zero_grad(set_to_none=True)
    loss_value = 0.0
    for index,(student, teacher, rollout, record) in enumerate(batch):
        teacher_logp = teacher_score(model, adapters, teacher, rollout)
        if teacher_anchor is None:
            teacher_anchor = (teacher, rollout, teacher_logp)
        student_logp = token_log_distributions(model, student, rollout)
        per_token = reverse_kl(student_logp, teacher_logp)
        if first_weights is None:
            loss = per_token.sum()/total_tokens
        else:
            # 首位置加权，其他位置的权重始终为 1。所有微批共享同一个分母。
            w = first_weights[index]
            loss = (per_token.sum() + (w-1)*per_token[0])/denominator
            record.update(first_weight=w, first_kl=per_token[0].detach().item(),batch_weight=denominator)
        if not torch.isfinite(loss) or loss.item() < -1e-5 or teacher_logp.requires_grad:
            raise RuntimeError("Expected finite KL against a detached teacher")
        record["mean_token_kl"] = per_token.detach().mean().item()
        position = next((i for i, token in enumerate(record["response_ids"]) if token in direction_ids), None)
        if position is not None:
            correct_word = record["options"]["AB".index(record["gold"])].lower()
            correct_id = direction_ids[0 if correct_word == "left" else 1]
            record["direction_index"] = position
            record["direction_kl"] = per_token[position].item()
            record["p_correct_direction_student"] = student_logp[position, correct_id].detach().exp().item()
            record["p_correct_direction_teacher"] = teacher_logp[position, correct_id].exp().item()
        loss_value += loss.item()
        loss.backward()
        del student_logp, per_token, loss
    grad_norm = torch.nn.utils.clip_grad_norm_(grad_inputs, max_norm=1.0, error_if_nonfinite=True).item()
    if grad_norm <= 0 or any(p.grad is None for p in grad_inputs):
        raise RuntimeError("Trainable LoRA tensors need nonzero gradients")
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("Base model weights must remain frozen")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss_value, grad_norm, total_tokens, teacher_anchor


@torch.no_grad()
def evaluate(evaluation, model, processor, adapters, direction_ids):
    rows = []
    for n, sample in enumerate(evaluation, start=1):
        original = render(sample)
        text = instructions(sample)
        inputs = build_inputs(processor, model.device, original, text)
        prefix_text = PREFIXES["x"].format(target=sample["target"])
        ids = processor.tokenizer.encode(prefix_text, add_special_tokens=False)
        prefix = torch.tensor([ids], device=model.device)
        gold_index = int(sample["options"]["AB".index(sample["gold"])].lower() == "right")
        row = dict(id=sample["id"], seed=sample["seed"], pair=sample["pair"], gold=sample["gold"],
                   options=" | ".join(sample["options"]))
        for setting, enabled in (("base", False), ("lora", True)):
            set_adapter_mode(adapters, enabled)
            _, text_out, choice, style, eos = generate(model, processor.tokenizer, inputs)
            logp = score_choices(model, processor, original, text, prefix, direction_ids)
            row.update({
                setting+"_response": text_out, setting+"_answer": choice, setting+"_answer_format": style,
                setting+"_eos": eos, setting+"_margin": logp[gold_index]-logp[1-gold_index],
                setting+"_direction_pred": "AB"[sample["options"].index("Left" if logp[0]>=logp[1] else "Right")],
            })
        rows.append(row)
        if n % 8 == 0:
            print(f"Evaluation {n}/{len(evaluation)} images", flush=True)
    return rows


def compare(rows, field):
    single = {mode: sum(row[mode+field] == row["gold"] for row in rows) for mode in ("base", "lora")}
    base_pairs = []
    lora_pairs = []
    for first, second in zip(rows[::2], rows[1::2]):
        base_pairs.append(all(r["base"+field] == r["gold"] for r in (first, second)))
        lora_pairs.append(all(r["lora"+field] == r["gold"] for r in (first, second)))
    changes = [int(lora)-int(base) for base, lora in zip(base_pairs, lora_pairs)]
    rng = random.Random(41)
    boot = sorted(statistics.mean(rng.choices(changes, k=len(changes))) for _ in range(4000))
    return dict(questions=len(rows), pairs=len(changes), base_correct=single["base"], lora_correct=single["lora"],
                base_both=sum(base_pairs), lora_both=sum(lora_pairs), improved_pairs=changes.count(1),
                harmed_pairs=changes.count(-1), delta=statistics.mean(changes), ci95=[boot[100], boot[3899]])


def write_report(path, stats):
    primary = stats["free_generation"]
    secondary = stats["fixed_prefix"]
    low, high = primary["ci95"]
    lines = [
        "# Phase 5 · 多批次 OPSD 小实验", "",
        f"训练使用 {stats['steps']} 对图，每次用当前学生在原图上重新生成。"
        "教师看圈图，沿学生的回答前缀评分。学生只更新语言模型末四层的 q_proj、v_proj LoRA。"
        "评估始终输入未参与训练的原图，比较同一冻结基座关闭和开启 LoRA 的表现。", "",
        "| 指标 | 基座 | 加载 LoRA |", "|---|---:|---:|",
        f"| 自由生成单题正确 | {primary['base_correct']}/{primary['questions']} | {primary['lora_correct']}/{primary['questions']} |",
        f"| 自由生成整对全对 | {primary['base_both']}/{primary['pairs']} | {primary['lora_both']}/{primary['pairs']} |",
        f"| 固定前缀整对全对 | {secondary['base_both']}/{secondary['pairs']} | {secondary['lora_both']}/{secondary['pairs']} |",
        "", f"自由生成中，改善 {primary['improved_pairs']} 对，带错 {primary['harmed_pairs']} 对。"
        f"整对全对率变化 {100*primary['delta']:+.1f} 个百分点，成对重采样 95% 区间 [{100*low:+.1f}, {100*high:+.1f}]。", "",
        f"评估中有 {stats['answers_changed']} 道题改变了选项。固定前缀下，正确方向相对错误方向的平均 log p 差"
        f"改变 {stats['mean_direction_margin_change']:+.4f} nat。", "",
        f"训练见到 {stats['train_questions']} 张图与 {stats['train_tokens']} 个回答 token。"
        f"教师重新打分的最大差异为 {stats['teacher_max_difference']}。"
        f"峰值 GPU 张量分配量 {stats['peak_allocated_mib']/1024:.2f} GiB。", "",
        "范围为一个训练种子、一个评估种子、合成困难左右题。训练 KL 来自每一步各自的学生轨迹，"
        "曲线会随题目和回答内容波动。这个小实验比较训练前后表现，对照教师的训练结果仍待后续实验。", "",
        "[逐题评估](evaluation.csv) · [每步记录](steps.csv) · [学生训练轨迹](training-rollouts.json) · [训练配置](summary.json) · [LoRA 权重](adapter.safetensors)", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--train-seed", type=int, default=20270103)
    parser.add_argument("--eval-seed", type=int, default=20270104)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--eval-pairs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.eval_pairs < 2 or args.eval_pairs % 2:
        parser.error("Use a positive step count and an even number of evaluation pairs")
    if args.train_seed == args.eval_seed or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use distinct train/eval seeds and a positive learning rate")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required")
    out = (args.out or ROOT/"runs"/time.strftime("opsd-pilot-%Y%m%d-%H%M%S")).resolve()
    if out.exists():
        parser.error(f"Output directory already exists: {out}")
    training, evaluation = prepare_data(args.train_seed, args.eval_seed, args.steps, args.eval_pairs)

    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.manual_seed(args.train_seed)
    path = args.model.resolve(strict=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    encoded = [processor.tokenizer.encode(word, add_special_tokens=False) for word in (" left", " right")]
    if any(len(ids) != 1 for ids in encoded):
        raise ValueError("Both direction choices must be single tokens")
    direction_ids = [ids[0] for ids in encoded]
    print(f"{path.name}: {args.steps} train pairs and {args.eval_pairs} unseen evaluation pairs", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    model.requires_grad_(False)
    adapters = attach_adapters(model, rank=8, alpha=16, last_layers=4)
    parameters = adapter_parameters(adapters)
    if {id(p) for p in parameters.values()} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Only LoRA parameters may be trained")
    optimizer = torch.optim.AdamW(parameters.values(), lr=args.lr, weight_decay=0)
    start = time.perf_counter()
    history = []
    records = []
    anchor = None
    for step, start_index in enumerate(range(0, len(training), 2), start=1):
        batch = rollout_pair(training[start_index:start_index+2], model, processor)
        loss, grad, tokens, current_anchor = optimize_batch(batch, model, adapters, parameters, optimizer, direction_ids)
        if anchor is None:
            anchor = current_anchor
        history.append(dict(step=step, pair=training[start_index]["pair"], rollout_tokens=tokens, kl=loss, grad_norm=grad))
        records.extend(dict(step=step, **item[3]) for item in batch)
        print(f"Train {step}/{args.steps} KL={loss:.5f} grad={grad:.5f}", flush=True)
    teacher_inputs, rollout, before = anchor
    teacher_difference = (teacher_score(model, adapters, teacher_inputs, rollout)-before).abs().max().item()
    if teacher_difference > 1e-6:
        raise RuntimeError("The frozen teacher's distribution changed")

    out.mkdir(parents=True, exist_ok=False)
    adapter_file = out/"adapter.safetensors"
    state = {name: param.detach().cpu().contiguous() for name, param in parameters.items()}
    if not any(t.count_nonzero().item() for name,t in state.items() if name.endswith(".lora_B")):
        raise RuntimeError("Expected updated LoRA tensors")
    save_file(state, adapter_file)
    reload_adapter(adapters, adapter_file)
    write_csv(out/"steps.csv", history)
    dump(out/"training-rollouts.json", records)
    dump(out/"train-samples.json", training)
    dump(out/"eval-samples.json", evaluation)
    rows = evaluate(evaluation, model, processor, adapters, direction_ids)
    write_csv(out/"evaluation.csv", rows)
    stats = dict(
        model=path.name, dtype=str(dtype), steps=args.steps, lr=args.lr, platform=str(torch.cuda.get_device_name()),
        torch=torch.__version__, transformers=transformers.__version__, train_seed=args.train_seed,
        eval_seed=args.eval_seed, rank=8, alpha=16, last_layers=4, max_tokens=MAX_TOKENS,
        train_questions=len(training), train_tokens=sum(row["rollout_tokens"] for row in history),
        teacher_max_difference=teacher_difference, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        elapsed_seconds=time.perf_counter()-start, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        free_generation=compare(rows, "_answer"), fixed_prefix=compare(rows, "_direction_pred"),
        answers_changed=sum(row["base_answer"] != row["lora_answer"] for row in rows),
        unparsed={m:sum(not row[m+"_answer"] for row in rows) for m in ("base","lora")},
        mean_direction_margin_change=statistics.mean(row["lora_margin"]-row["base_margin"] for row in rows),
    )
    dump(out/"summary.json", stats)
    write_report(out/"report.md", stats)
    print(out/"report.md")


if __name__ == "__main__":
    main()
