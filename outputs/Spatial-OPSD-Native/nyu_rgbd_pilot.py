"""Build a scene-disjoint NYU Depth V2 pilot and probe its privileged teacher."""

import argparse
import json
import math
import random
import re
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import strftime

import numpy as np
from PIL import Image


OBJECTS = {
    "bed", "bookshelf", "cabinet", "chair", "desk", "door", "dresser", "lamp",
    "refrigerator", "shelf", "sink", "sofa", "table", "television", "toilet",
    "whiteboard", "window",
}
SOURCE_URL = "https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html"
IMAGE_PIXELS = 262144


def read_matlab_strings(source, key):
    return [
        "".join(chr(int(code)) for code in source[reference][...].ravel() if code).strip()
        for reference in source[key][...].ravel()
    ]


def measure_objects(labels, instances, depth, names):
    results = []
    valid = np.isfinite(depth) & (depth > 0)
    for label in np.unique(labels):
        if not 0 < label <= len(names) or names[label - 1] not in OBJECTS:
            continue
        mask = labels == label
        area = int(mask.sum())
        if area < 700:
            continue
        instance_ids = np.unique(instances[mask])
        if len(instance_ids) != 1 or instance_ids[0] == 0:
            continue
        values = depth[mask & valid]
        if len(values) < 0.60 * area:
            continue
        q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75]).tolist()
        results.append({
            "name": names[label - 1], "label_id": int(label),
            "instance_id": int(instance_ids[0]), "depth_m": median,
            "q25_m": q25, "q75_m": q75, "valid_depth_fraction": len(values) / area,
        })
    return results


def write_example(source, frame, scene, split, pair, answer, destination):
    near, far = pair
    options = [near, far] if answer == "A" else [far, near]
    question = (
        "Which object is closer to the camera along the viewing direction? "
        "Compare the typical depth of each visible object.\n"
        f"A. {options[0]['name']}\nB. {options[1]['name']}\n"
        "Answer with the option letter only."
    )
    evidence = (
        "Kinect depth measurements aligned to the RGB frame. The values are median "
        "surface depths along the camera's viewing axis, in meters.\n"
        + "\n".join(f"{item['name']}: {item['depth_m']:.3f} m" for item in options)
    )
    sample_id = f"nyu-{frame + 1:04d}"
    image_path = f"images/{sample_id}.png"
    rgb = Image.fromarray(source["images"][frame].transpose(2, 1, 0))
    if rgb.width * rgb.height > IMAGE_PIXELS:
        scale = math.sqrt(IMAGE_PIXELS / (rgb.width * rgb.height))
        rgb = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)), Image.Resampling.BICUBIC)
    rgb.save(destination / image_path)
    prompt = "<image>\n" + question
    row = {
        "student_messages": [{"role": "user", "content": prompt}],
        "teacher_messages": [{"role": "user", "content": prompt + "\n\n" + evidence}],
        "images": [image_path], "label": "",
    }
    metadata = {
        "id": sample_id, "matlab_frame_index": frame + 1, "scene": scene,
        "split": split, "image": image_path, "answer": answer, "options": options,
    }
    return row, metadata


def prepare(args, excluded_scenes=()):
    import h5py

    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    train_answers = list("AB" * (args.train // 2))
    eval_answers = list("AB" * (args.eval // 2))
    rng.shuffle(train_answers)
    rng.shuffle(eval_answers)
    assignments = [("train", answer) for answer in train_answers]
    assignments += [("eval", answer) for answer in eval_answers]

    with TemporaryDirectory(dir=destination.parent) as temporary, h5py.File(args.source, "r") as source:
        work = Path(temporary) / "pilot"
        (work / "images").mkdir(parents=True)
        scenes = read_matlab_strings(source, "scenes")
        names = [name.lower() for name in read_matlab_strings(source, "names")]
        images = source["images"]
        expected_geometry_shape = (len(scenes), *images.shape[2:])
        if images.ndim != 4 or images.shape[:2] != (len(scenes), 3) or any(
            source[key].shape != expected_geometry_shape for key in ("labels", "instances", "rawDepths")
        ):
            raise ValueError("Unexpected MATLAB HDF5 RGB/depth/mask dimensions")

        frames = list(range(len(scenes)))
        rng.shuffle(frames)
        used_scenes = set(excluded_scenes)
        dataset = {"train": [], "eval": []}
        manifest = []
        for frame in frames:
            scene = scenes[frame]
            if not scene or scene in used_scenes:
                continue
            objects = measure_objects(
                source["labels"][frame].T, source["instances"][frame].T,
                source["rawDepths"][frame].T, names,
            )
            rng.shuffle(objects)
            for first, second in combinations(objects, 2):
                near, far = sorted((first, second), key=lambda item: item["depth_m"])
                if far["q25_m"] - near["q75_m"] < 0.20 or far["depth_m"] - near["depth_m"] < 0.35:
                    continue
                split, answer = assignments[len(manifest)]
                row, record = write_example(source, frame, scene, split, (near, far), answer, work)
                dataset[split].append(row)
                manifest.append(record)
                used_scenes.add(scene)
                break
            if len(manifest) == len(assignments):
                break
        if len(manifest) != len(assignments):
            raise ValueError(f"Only found {len(manifest)} of {len(assignments)} requested distinct scenes")
        for split, rows in dataset.items():
            (work / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
        (work / "manifest.json").write_text(json.dumps({
            "source": "NYU Depth V2 labeled set", "source_url": SOURCE_URL,
            "source_file": args.source.name, "seed": args.seed,
            "depth_field": "rawDepths", "image_max_pixels": IMAGE_PIXELS, "examples": manifest,
        }, indent=2) + "\n", encoding="utf-8")
        work.rename(destination)

    print(f"Prepared {args.train} train and {args.eval} eval samples from distinct scenes: {destination}")


def probe_conditions(sample, record, rgb, controls):
    plain = sample["student_messages"][0]["content"].removeprefix("<image>\n")
    teacher = sample["teacher_messages"][0]["content"].removeprefix("<image>\n")
    yield "plain", rgb, plain
    yield "privileged", rgb, teacher
    if controls:
        yield "gray", Image.new("RGB", rgb.size, (128, 128, 128)), plain
        a, b = record["options"]
        def line(obj, depth):
            return f"{obj['name']}: {depth['depth_m']:.3f} m"
        prefix, first, second = teacher.rsplit("\n", 2)
        if (first, second) != (line(a, a), line(b, b)):
            raise ValueError(f"Unexpected depth evidence in {record['id']}")
        yield "wrong", rgb, "\n".join((prefix, line(a, b), line(b, a)))


def swap_options(question, record):
    # Keep the object-depth lines in their original order. Only the choices move.
    a, b = (obj["name"] for obj in record["options"])
    text = f"\nA. {a}\nB. {b}\n"
    if question.count(text) != 1:
        raise ValueError(f"Unexpected options in {record['id']}")
    return question.replace(text, f"\nA. {b}\nB. {a}\n")


def probe(args):
    import torch
    from transformers import AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration

    data = args.data.resolve(strict=True)
    model_path = args.model.resolve(strict=True)
    suffix = "-swapped" if args.swap_options else ""
    if args.reverse_evidence:
        suffix += "-reversed"
    out = data / strftime(f"teacher-probe-{args.split}{suffix}-%Y%m%d-%H%M%S.json")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    truth = {row["image"]: row for row in manifest["examples"] if row["split"] == args.split}
    samples = [json.loads(line) for line in (data / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines()]
    if not samples or len(samples) != len(truth):
        raise ValueError("Samples and manifest disagree")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
    ).eval()
    config = GenerationConfig(
        do_sample=False, max_new_tokens=12,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=model.generation_config.pad_token_id,
    )
    results = []
    with torch.inference_mode():
        for sample in samples:
            image_path, = sample["images"]
            record = truth.pop(image_path)
            row = {"id": record["id"], "scene": record["scene"], "gold": record["answer"]}
            if args.swap_options:
                row["gold"] = {"A": "B", "B": "A"}[row["gold"]]
            with Image.open(data / image_path) as opened:
                rgb = opened.convert("RGB")
            for mode, image, question in probe_conditions(sample, record, rgb, args.controls):
                if args.swap_options:
                    question = swap_options(question, record)
                if args.reverse_evidence and mode in ("privileged", "wrong"):
                    prefix, first, second = question.rsplit("\n", 2)
                    question = "\n".join((prefix, second, first))
                chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
                prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
                tokens = model.generate(**inputs, generation_config=config)[0, inputs["input_ids"].shape[1]:]
                raw = processor.tokenizer.decode(tokens.tolist(), skip_special_tokens=True).strip()
                match = re.match(r"^(?:answer\s*:\s*)?\(?([AB])(?=\s|[.、):]|$)", raw, re.I)
                row[mode] = {"output": raw, "choice": match.group(1).upper() if match else None}
            results.append(row)
            print(f"{len(results)}/{len(samples)} {row['id']}", flush=True)

    summary = {}
    modes = ["plain", "privileged"] + (["gray", "wrong"] if args.controls else [])
    for mode in modes:
        summary[mode] = {
            "correct": sum(row[mode]["choice"] == row["gold"] for row in results),
            "unparsed": sum(row[mode]["choice"] is None for row in results),
            "total": len(results),
        }
    report = {"model": str(model_path), "split": args.split, "summary": summary, "examples": results}
    report["swapped_options"] = args.swap_options
    report["reversed_evidence"] = args.reverse_evidence
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(summary, indent=2))
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("prepare")
    builder.add_argument("source", type=Path, help="Official NYU Depth V2 labeled .mat file")
    builder.add_argument("output", type=Path)
    builder.add_argument("--train", type=int, default=32)
    builder.add_argument("--eval", type=int, default=16)
    builder.add_argument("--seed", type=int, default=42)
    evaluator = commands.add_parser("probe")
    evaluator.add_argument("data", type=Path)
    evaluator.add_argument("model", type=Path)
    evaluator.add_argument("--split", choices=("train", "eval"), default="train")
    evaluator.add_argument("--controls", action="store_true", help="Include a gray frame and swapped depths")
    evaluator.add_argument("--swap-options", action="store_true", help="Exchange A and B without changing depth lines")
    evaluator.add_argument("--reverse-evidence", action="store_true", help="Reverse depth lines while preserving object-depth associations")
    args = parser.parse_args()
    if args.command == "prepare":
        if any(count < 2 or count % 2 for count in (args.train, args.eval)):
            builder.error("Split sizes must be positive even integers for balanced A/B options")
        prepare(args)
    else:
        probe(args)


if __name__ == "__main__":
    main()
