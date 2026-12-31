"""Compare two relation tokens under a shared prefix and controlled images."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

from PIL import Image

from sequence_probe import build_inputs, extend_inputs


RELATION_PAIRS = {"x": (" left", " right"), "y": (" above", " below")}


def find_shared_prefix(responses, candidate_ids):
    first, second = (row["response_ids"] for row in responses)
    for index, (left, right) in enumerate(zip(first, second)):
        if left != right:
            if {left, right} == set(candidate_ids):
                return first[:index]
            break
    raise ValueError("The two responses must share a prefix up to the opposite relation tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing sequence run with responses.json")
    parser.add_argument("--pair", default="y-000", help="An above/below or left/right pair in that run")
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    args = parser.parse_args()
    run = args.run.resolve()
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    all_responses = json.loads((run / "responses.json").read_text(encoding="utf-8"))
    responses = sorted(
        (item for item in all_responses if item["pair"] == args.pair), key=lambda item: item["id"]
    )
    if len(responses) != 2 or responses[0]["task"] not in RELATION_PAIRS:
        parser.error("Choose a left/right or above/below pair present in responses.json")
    first, second = responses
    normal_prompt = first["prompts"]["normal"]
    if any(row["prompts"][mode] != normal_prompt for row in responses for mode in ("normal", "gray")):
        raise ValueError("Original and gray probes need the same text prompt")

    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    path = args.model.resolve(strict=True)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    tokenizer = processor.tokenizer
    candidates = RELATION_PAIRS[first["task"]]
    encodings = [tokenizer.encode(word, add_special_tokens=False) for word in candidates]
    if any(len(encoded) != 1 for encoded in encodings):
        raise ValueError("Each relation must be a single token for this probe")
    candidate_ids = [encoded[0] for encoded in encodings]
    prefix = find_shared_prefix(responses, candidate_ids)
    prefix_text = tokenizer.decode(prefix, clean_up_tokenization_spaces=False)
    print("Shared response prefix:", repr(prefix_text), flush=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    response_prefix = torch.tensor([prefix], device=model.device)
    image_folder = run.parent / summary["split"] / "images"
    rows = []
    with torch.inference_mode():
        for image_id in (first["id"], second["id"], "gray"):
            with Image.open(image_folder / (image_id + ".png")) as image:
                inputs = build_inputs(processor, model.device, image.convert("RGB"), normal_prompt)
            batch = extend_inputs(inputs, response_prefix)
            logits = model(**batch, logits_to_keep=1, use_cache=False).logits[0, -1].float()
            logp_first, logp_second = logits.log_softmax(dim=-1)[candidate_ids].tolist()
            best = 0 if logp_first >= logp_second else 1
            observed = next((row for row in responses if row["id"] == image_id), None)
            rows.append({
                "image": image_id,
                "prefix": prefix_text,
                "gold_option": observed["gold"] if observed else "",
                "candidate_1": candidates[0].strip(),
                "candidate_2": candidates[1].strip(),
                "logp_1": logp_first,
                "logp_2": logp_second,
                "p_1": math.exp(logp_first),
                "p_2": math.exp(logp_second),
                "preferred_of_two": candidates[best].strip(),
            })
    destination = run / f"relations-{args.pair}-{time.time_ns()}.csv"
    with destination.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['image']:>10}  {row['candidate_1']}={row['p_1']:.5%}  "
              f"{row['candidate_2']}={row['p_2']:.5%}  prefers {row['preferred_of_two']}")
    print(destination)


if __name__ == "__main__":
    main()
