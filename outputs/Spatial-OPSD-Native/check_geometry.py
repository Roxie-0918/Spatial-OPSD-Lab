"""Check the synthetic data with the unmodified official JSONL and chat helpers."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import runpy
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from prepare_geometry import ROOT, project, to_example

UPSTREAM_COMMIT = "f977e4ea2bd8f8c1c8f40f07af54e3ffa1efe111"
DEPENDENCIES = ("datasets", "ray", "sglang", "sglang_router", "peft", "torchdata", "triton")


class LocalRead:
    def is_rank_0(self):
        return False


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def validate_records(data):
    manifest = json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    records = {}
    image_hashes = set()
    for split in ("train", "eval"):
        rows = read_lines(data/f"{split}.jsonl")
        scenes = [scene for scene in manifest["examples"] if scene["split"] == split]
        assert len(rows) == len(scenes)
        assert set(Counter(scene["pair"] for scene in scenes).values()) == {2}
        for row, scene in zip(rows, scenes):
            assert row == to_example(scene, scene["image"])
            assert row["label"] == ""
            expected = min(scene["cubes"], key=lambda cube: cube["center_m"][2])["name"]
            assert scene["answer"] == "AB"[scene["options"].index(expected)]
            for cube in scene["cubes"]:
                assert all(math.isclose(a, b) for a, b in zip(project(cube["center_m"]), cube["projected_center_px"]))
            with Image.open(data/scene["image"]) as image:
                assert image.mode == "RGB" and image.size == (320, 320)
                digest = hashlib.sha256(image.tobytes()).hexdigest()
            assert digest not in image_hashes
            image_hashes.add(digest)
        assert all(a["pair"] == b["pair"] and a["question"] == b["question"] and a["answer"] != b["answer"]
                   for a, b in zip(scenes[::2], scenes[1::2]))
        records[split] = rows
    records["smoke"] = read_lines(data/"smoke.jsonl")
    assert records["smoke"] == records["train"][:2]
    return records


def check_official_helpers(upstream, data, records, model, cache):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_DATASETS_CACHE"] = "ds"
    sys.path.insert(0, str(upstream))
    # These official helpers import without the distributed trainer's PEFT and SGLang packages.
    helpers = runpy.run_path(str(upstream/"kdflow"/"datasets"/"utils.py"))
    from transformers import AutoProcessor
    import torch

    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    result = {}
    for name, expected_rows in records.items():
        actual = helpers["blending_datasets"](str(data/f"{name}.jsonl"), strategy=LocalRead())
        helpers["validate_dataset_columns"](
            actual, input_key="student_messages", teacher_input_key="teacher_messages", image_key="images", label_key="label"
        )
        assert len(actual) == len(expected_rows)
        max_tokens = [0, 0]
        for row, expected in zip(actual, expected_rows):
            assert row == expected
            with Image.open(data/row["images"][0]) as image:
                inputs = []
                for i, key in enumerate(("student_messages", "teacher_messages")):
                    messages = helpers["convert_to_openai_messages"](row[key], expand_image=True)
                    formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    assert ("Camera-frame geometry." in formatted) == (i == 1)
                    batch = processor(text=[formatted], images=[image], return_tensors="pt")
                    max_tokens[i] = max(max_tokens[i], batch["input_ids"].shape[1])
                    inputs.append(batch)
                assert torch.equal(inputs[0]["pixel_values"], inputs[1]["pixel_values"])
        assert max(max_tokens) < 2048
        result[name] = {"rows": len(actual), "max_student_tokens": max_tokens[0], "max_teacher_tokens": max_tokens[1]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=ROOT.parent.parent/"work"/"spatial-opsd-upstream")
    parser.add_argument("--data", type=Path, default=ROOT/"geometry-data")
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    args = parser.parse_args()
    upstream, data, model = (p.resolve(strict=True) for p in (args.upstream,args.data,args.model))
    commit = subprocess.check_output(
        ["git","-C",str(upstream),"rev-parse","HEAD"], text=True
    ).strip()
    assert commit == UPSTREAM_COMMIT
    records = validate_records(data)
    # Keep cache paths short enough for Arrow and file locks on Windows.
    scratch = ROOT.parent.parent/"work"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hf-", dir=scratch) as temp:
        cwd = Path.cwd()
        os.chdir(temp)
        try:
            checks = check_official_helpers(upstream, data, records, model, Path(temp))
        finally:
            os.chdir(cwd)
    from safetensors import safe_open

    count = 0
    for shard in model.glob("model*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as weights:
            count += sum(math.prod(weights.get_slice(k).get_shape()) for k in weights.keys())
    assert count > 0
    stats = {
        "upstream_commit": commit,
        "official_jsonl_and_message_helpers": checks,
        "local_missing_dependencies": [name for name in DEPENDENCIES if importlib.util.find_spec(name) is None],
        "model_parameters_in_checkpoint": count,
        "bf16_weight_gib": count*2/2**30,
        "bf16_student_weight_and_grad_gib": count*4/2**30,
        "ran_official_training": False,
    }
    (ROOT/"preflight.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
