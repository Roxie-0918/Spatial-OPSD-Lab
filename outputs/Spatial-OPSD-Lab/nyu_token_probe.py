"""Phase 4.4. Score the first answer token on NYU development scenes only."""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "Spatial-OPSD-Native"))
from nyu_rgbd_pilot import probe_conditions, swap_options

ORDERS = {"original": "", "swapped": "-swapped", "aligned": "-swapped-reversed"}
MODES = ("plain", "gray", "privileged", "wrong")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def next_logp(processor, model, image, question):
    # 与前一轮自由生成使用相同的提示。回答前缀为空，不把正确答案拼入输入。
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
    return logits.double().log_softmax(dim=-1)


def summarize(scores, ids, gold, tokenizer):
    # Δ 默认跟踪学生实际首 token。另列正确字母的 Δ，用于离线分析。
    s, g, t, w = (scores[m] for m in MODES)
    kl = (s.exp() * (s - t)).sum().item()
    if not math.isfinite(kl) or kl < -1e-10:
        raise ValueError(f"Invalid KL: {kl}")
    student_id = int(s.argmax())
    row = dict(gold=gold, student_token=tokenizer.decode([student_id]), reverse_kl=max(0., kl))
    for key, idx in (("", student_id), ("_gold", ids[gold])):
        row["delta_vis" + key] = (s[idx] - g[idx]).item()
        row["delta_priv" + key] = (t[idx] - s[idx]).item()
        row["delta_true_wrong" + key] = (t[idx] - w[idx]).item()
    for m in MODES:
        lp = scores[m]
        row[m + "_top"] = tokenizer.decode([int(lp.argmax())])
        for letter, idx in ids.items():
            row[f"{m}_p_{letter}"] = lp[idx].exp().item()
        row[m + "_p_other"] = max(0., 1. - row[m + "_p_A"] - row[m + "_p_B"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/nyu-pilot")
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--id", help="只看一题，如 nyu-0355")
    args = parser.parse_args()
    data = args.data.resolve(strict=True)
    model_path = args.model.resolve(strict=True)
    meta = {r["image"]: r for r in read(data / "manifest.json")["examples"] if r["split"] == "train"}
    samples = [json.loads(l) for l in (data / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(samples) != len(meta) or {r["images"][0] for r in samples} != meta.keys():
        raise ValueError("Train split and manifest disagree")
    samples = [r for r in samples if not args.id or meta[r["images"][0]]["id"] == args.id]
    if not samples:
        parser.error("Unknown development id")
    samples.sort(key=lambda r: meta[r["images"][0]]["id"] != "nyu-0355")
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tok = processor.tokenizer
    ids = {}
    for letter in "AB":
        token_id, = tok.encode(letter, add_special_tokens=False)
        ids[letter] = token_id
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}).eval()
    out = data / time.strftime("token-%Y%m%d-%H%M%S")
    out.mkdir(exist_ok=False)
    with torch.inference_mode(), (out / "tokens.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = None
        for i, sample in enumerate(samples, 1):
            path, = sample["images"]
            record = meta[path]
            with Image.open(data / path) as img:
                rgb = img.convert("RGB")
            cache = {}
            for order in ORDERS:
                scores = {}
                for mode, image, question in probe_conditions(sample, record, rgb, True):
                    if order != "original":
                        question = swap_options(question, record)
                    if order == "aligned" and mode in ("privileged", "wrong"):
                        prefix, a, b = question.rsplit("\n", 2)
                        question = "\n".join((prefix, b, a))
                    key = (mode == "gray", question)
                    if key not in cache:
                        cache[key] = next_logp(processor, model, image, question)
                    scores[mode] = cache[key]
                gold = record["answer"]
                if order != "original":
                    gold = {"A": "B", "B": "A"}[gold]
                row = dict(id=record["id"], order=order, **summarize(scores, ids, gold, tok))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                if i == 1:
                    print(row, flush=True)
            f.flush()
            print(i, len(samples), record["id"], flush=True)
    info = dict(model=str(model_path), split="train", torch=torch.__version__,
                transformers=transformers.__version__, ids=ids, examples=len(samples),
                vocab_size=scores["plain"].numel(), dtype="bf16", temperature=1)
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
