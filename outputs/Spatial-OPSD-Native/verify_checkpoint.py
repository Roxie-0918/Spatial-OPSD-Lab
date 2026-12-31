"""Verify a Qwen3-VL checkpoint or compare it with the base on held-out images."""
import argparse
import json
import os
import re
from pathlib import Path


def load_eval_data(data):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    truth = {row["image"]: row for row in manifest["examples"] if row["split"] == "eval"}
    examples = []
    with (data / "eval.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            sample = json.loads(line)
            image, = sample["images"]
            example = truth.pop(image)
            message, = sample["student_messages"]
            question = message["content"].removeprefix("<image>\n")
            if question != example["question"] or example["answer"] not in ("A", "B"):
                raise ValueError(f"Invalid evaluation manifest entry for {image}")
            examples.append({key: example[key] for key in ("id", "pair", "image", "question", "answer")})
    if not examples or truth:
        raise ValueError("Evaluation samples and manifest must agree")
    return examples


def parse_choice(answer):
    match = re.match(r"^(?:answer\s*:\s*)?\(?([AB])(?=\s|[.、):]|$)", answer.strip(), re.I)
    return match.group(1).upper() if match else None


def summarize(rows, key):
    pairs = {}
    correct = 0
    unparsed = 0
    for row in rows:
        choice = row[key]["choice"]
        hit = choice == row["gold"]
        correct += hit
        unparsed += choice is None
        pairs.setdefault(row["pair"], []).append(hit)
    if any(len(hits) != 2 for hits in pairs.values()):
        raise ValueError("Each held-out pair must contain two images")
    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows),
        "both_correct_pairs": sum(all(hits) for hits in pairs.values()),
        "total_pairs": len(pairs),
        "unparsed": unparsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Initial model with the image processor assets")
    parser.add_argument("checkpoint", type=Path, nargs="?", help="Full student checkpoint from the official run")
    parser.add_argument("--eval-output", type=Path, help="Evaluate all held-out images and save a JSON report")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "geometry-data")
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else None
    if checkpoint is None and args.eval_output is None:
        parser.error("Pass a student checkpoint or select --eval-output")
    if checkpoint is not None:
        if base == checkpoint:
            parser.error("Pass the student checkpoint separately from the initial model")
        if not (checkpoint / "config.json").is_file() or not list(checkpoint.glob("model*.safetensors")):
            parser.error("The student checkpoint needs config.json and model*.safetensors")
    if args.eval_output and (args.eval_output.exists() or not args.eval_output.parent.is_dir()):
        parser.error("Use a new evaluation output path in an existing directory")
    os.environ["HF_HUB_OFFLINE"] = "1"

    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("Run this reload check on the GPU host")
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    data = args.data.resolve(strict=True)
    def greedy_config(generation):
        return GenerationConfig(do_sample=False, max_new_tokens=12,
                                pad_token_id=generation.pad_token_id, eos_token_id=generation.eos_token_id)

    def generate(model_path, examples, config=None):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}
        ).eval()
        if config is None:
            config = greedy_config(model.generation_config)
        answers = []
        with torch.inference_mode():
            for example in examples:
                chat = [{"role": "user", "content": [
                    {"type": "image"}, {"type": "text", "text": example["question"]}
                ]}]
                prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                with Image.open(data / example["image"]) as image:
                    inputs = processor(text=[prompt], images=[image.convert("RGB")],
                                       return_tensors="pt").to(model.device)
                ids = model.generate(**inputs, generation_config=config)[0, inputs["input_ids"].shape[1]:]
                answers.append(processor.tokenizer.decode(ids.tolist(), skip_special_tokens=True).strip())
        return answers

    if not args.eval_output:
        with (data / "eval.jsonl").open(encoding="utf-8") as stream:
            row = json.loads(next(stream))
        sample = {"question": row["student_messages"][0]["content"].removeprefix("<image>\n"),
                  "image": row["images"][0]}
        answer, = generate(checkpoint, [sample])
        if not answer:
            raise RuntimeError("Reloaded checkpoint returned an empty response")
        print(json.dumps({"checkpoint": str(checkpoint), "image": sample["image"], "answer": answer}, ensure_ascii=False))
        return

    config = greedy_config(GenerationConfig.from_pretrained(base, local_files_only=True))
    examples = load_eval_data(data)
    rows = [{"id": item["id"], "pair": item["pair"], "image": item["image"], "gold": item["answer"]}
            for item in examples]
    models = {"base": base}
    if checkpoint:
        models["trained"] = checkpoint
    summary = {}
    for key, model_path in models.items():
        print(f"Evaluating {key} on {len(examples)} images", flush=True)
        for row, answer in zip(rows, generate(model_path, examples, config), strict=True):
            row[key] = {"response": answer, "choice": parse_choice(answer)}
        torch.cuda.empty_cache()
        summary[key] = summarize(rows, key)
    if checkpoint:
        summary["accuracy_change_pp"] = round(100 * (summary["trained"]["accuracy"] - summary["base"]["accuracy"]), 6)
    report = {
        "models": {key: str(path) for key, path in models.items()},
        "data": str(data), "torch": torch.__version__, "transformers": transformers.__version__,
        "dtype": "bfloat16", "max_new_tokens": config.max_new_tokens,
        "summary": summary, "examples": rows,
    }
    with args.eval_output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(args.eval_output)


if __name__ == "__main__":
    main()
