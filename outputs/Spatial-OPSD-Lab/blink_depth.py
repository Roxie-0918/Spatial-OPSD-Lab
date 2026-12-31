"""Phase 4.5. Frozen-model evaluation on BLINK Relative_Depth val."""
import argparse
import csv
import hashlib
import io
import json
import re
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parents[1] / "work/blink-depth-val.parquet"
SHA256 = "4cd1d5840a2f9e3ad86b310865bd44a29555344b0c6b67b36f9ab1c1029a4d1a"
SOURCE = "https://huggingface.co/datasets/BLINK-Benchmark/BLINK/blob/main/Relative_Depth/val-00000-of-00001.parquet"
SUFFIX = "\nAnswer with the option letter only."


def load_data(path):
    import pyarrow.parquet as pq
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("File differs from the pinned BLINK Relative_Depth validation file")
    rows = pq.read_table(path).to_pylist()
    if len(rows) != 124 or {r["idx"] for r in rows} != {f"val_Relative_Depth_{i}" for i in range(1,125)}:
        raise ValueError("Unexpected BLINK IDs")
    for r in rows:
        if r["answer"] not in ("(A)", "(B)") or r["choices"] != ["A is closer", "B is closer"]:
            raise ValueError(r["idx"])
    return rows


def parse_strict(text):
    match = re.fullmatch(r"(?:Answer\s*:\s*)?(?:\(([AB])\)|([AB]))[.。]?", text.strip(), re.I)
    return (match[1] or match[2]).upper() if match else ""


def parse(text):
    # 允许逐字复述选项，拒绝矛盾或同时选择两个物体的输出。
    strict = parse_strict(text)
    if strict:
        return strict
    match = re.fullmatch(r"(?:Answer\s*:\s*)?(?:\(([AB])\)\s*)?([AB]) is closer[.。]?", text.strip(), re.I)
    if match and (not match[1] or match[1].upper() == match[2].upper()):
        return match[2].upper()
    return ""


def reverse_lines(prompt):
    # 只调换两个选项行的显示顺序，不改图中标记、字母的含义和答案。
    prefix, a, b = prompt.rsplit("\n", 2)
    if (a, b) != ("(A) A is closer", "(B) B is closer"):
        raise ValueError("Unexpected choices")
    return "\n".join([prefix, b, a])


def predict(model, proc, config, image, prompt, ids):
    # 仅送入图像、公开题面和统一格式指令，不提供数据集答案。
    chat = [{"role": "user", "content": [{"type":"image"}, {"type":"text","text":prompt}]}]
    text = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = proc(text=[text], images=[image], return_tensors="pt").to(model.device)
    result = model.generate(**batch, generation_config=config)
    generated = result.sequences[0, batch.input_ids.shape[1]:]
    raw = proc.tokenizer.decode(generated.tolist(), skip_special_tokens=True).strip()
    logp = result.logits[0][0].double().log_softmax(-1)
    a,b = logp[ids].tolist()
    return dict(raw=raw, choice=parse(raw), strict=parse_strict(raw), logp_A=a, logp_B=b,
                forced="A" if a >= b else "B", tie=a==b, first=int(generated[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT)
    ap.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    ap.add_argument("--limit", type=int, choices=range(1,125), metavar="1..124")
    ap.add_argument("--reverse-lines", action="store_true", help="List B before A without relabeling the marked points")
    ap.add_argument("--out", type=Path, default=ROOT/"runs"/time.strftime("blink-depth-%Y%m%d-%H%M%S"))
    args = ap.parse_args()
    rows = load_data(args.data)[:args.limit]
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, GenerationConfig
    path = args.model.resolve(strict=True)
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    ids = []
    for letter in "AB":
        token, = proc.tokenizer.encode(letter, add_special_tokens=False)
        ids.append(token)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map={"":0}).eval()
    config = GenerationConfig(do_sample=False, max_new_tokens=12, output_logits=True,
                              return_dict_in_generate=True, eos_token_id=model.generation_config.eos_token_id,
                              pad_token_id=model.generation_config.pad_token_id)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/"images").mkdir()
    print(out, flush=True)
    info = dict(dataset="BLINK-Benchmark/BLINK", task="Relative_Depth", split="val",
                n=len(rows), sha256=SHA256, source=SOURCE, model=str(path), dtype="bf16",
                torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                ids=ids, suffix=SUFFIX, max_new_tokens=config.max_new_tokens, do_sample=False,
                reverse_lines=args.reverse_lines)
    (out/"run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    results, gray_cache = [], {}
    with torch.inference_mode(), (out/"predictions.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        for i,item in enumerate(rows,1):
            raw = item["image_1"]["bytes"]
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            prompt = (reverse_lines(item["prompt"]) if args.reverse_lines else item["prompt"]) + SUFFIX
            student = predict(model,proc,config,image,prompt,ids)
            key = (image.size, prompt)
            if key not in gray_cache:
                gray_cache[key] = predict(model,proc,config,Image.new("RGB",image.size,(128,128,128)),prompt,ids)
            gray = gray_cache[key]
            gold = item["answer"][1]
            row = dict(idx=item["idx"], gold=gold, prompt=prompt)
            for mode,output in (("rgb",student),("gray",gray)):
                row.update({mode+"_"+k:v for k,v in output.items()})
            for letter in "AB":
                row["delta_vis_"+letter] = student["logp_"+letter] - gray["logp_"+letter]
            row["delta_vis_gold"] = row["delta_vis_"+gold]
            if i == 1:
                writer = csv.DictWriter(stream,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            (out/"images"/(item["idx"]+".jpg")).write_bytes(raw)
            results.append(dict(idx=item["idx"],answer=item["answer"],full_prediction=student["raw"],
                                prediction="("+student["choice"]+")" if student["choice"] else ""))
            if i % 10 == 0 or i == len(rows):
                print(f"{i}/{len(rows)}",flush=True)
    (out/"Relative_Depth.json").write_text(json.dumps({"val":results,"test":[]},indent=2), encoding="utf-8")
    print("RGB correct",sum(r["answer"]==r["prediction"] for r in results),"/",len(results))
    print("Unparsed",sum(not r["prediction"] for r in results))


if __name__ == "__main__":
    main()
