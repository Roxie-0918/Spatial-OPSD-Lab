"""Generate small, answer-free KDFlow JSONL splits with synthetic camera geometry."""
import argparse
import itertools
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SIZE = 320
FOCAL = 280
CENTER = SIZE / 2
HALF_SIDE = 0.16
COLORS = {
    "blue": (42, 108, 221), "green": (31, 145, 86), "orange": (235, 132, 33),
    "purple": (145, 62, 174), "red": (211, 58, 50), "teal": (28, 149, 153),
}


def project(point):
    x, y, z = point
    return (CENTER + FOCAL*x/z, CENTER + FOCAL*y/z)


def cuboid_faces(center, color):
    vertices = {
        signs: tuple(value + HALF_SIDE*sign for value, sign in zip(center, signs))
        for signs in itertools.product((-1, 1), repeat=3)
    }
    faces = []
    # Only draw the faces that point toward the camera at the origin.
    for axis, light in enumerate((0.76, 1.13, 0.95)):
        for sign in (-1, 1):
            if -center[axis]*sign <= HALF_SIDE:
                continue
            keys = []
            for first, second in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
                key = [first, second]
                key.insert(axis, sign)
                keys.append(tuple(key))
            points = [vertices[key] for key in keys]
            depth = sum(p[2] for p in points)/len(points)
            rgb = tuple(min(255, round(c*light)) for c in color)
            faces.append((depth, [project(p) for p in points], rgb))
    return faces


def render(cubes):
    image = Image.new("RGB", (SIZE, SIZE), (242, 245, 248))
    draw = ImageDraw.Draw(image)
    faces = [
        face for cube in cubes
        for face in cuboid_faces(cube["center_m"], COLORS[cube["name"]])
    ]
    for _, polygon, fill in sorted(faces, key=lambda item: item[0], reverse=True):
        draw.polygon(polygon, fill=fill, outline=(61, 67, 76), width=1)
    return image


def generate(seed, pairs):
    rng = random.Random(seed)
    for index in range(pairs):
        colors = rng.sample(list(COLORS), 2)
        left_near = bool(rng.getrandbits(1))
        near, far = rng.uniform(1.55, 2.10), rng.uniform(2.65, 3.55)
        depths = (near, far) if left_near else (far, near)
        positions = []
        for sign, z in zip((-1, 1), depths):
            u = sign*rng.uniform(47, 85)
            v = rng.uniform(-38, 38)
            positions.append((u*z/FOCAL, v*z/FOCAL, z))
        if rng.getrandbits(1):
            colors.reverse()
        options = list(colors)
        rng.shuffle(options)
        question = (
            "Which cube center has the smaller depth along the camera's viewing axis?\n"
            f"A. {options[0].capitalize()} cube\nB. {options[1].capitalize()} cube\n"
            "Reply with the option letter only."
        )
        for side in (0, 1):
            assignment = colors if side == 0 else list(reversed(colors))
            cubes = [
                {"name": color, "center_m": list(pos), "projected_center_px": list(project(pos))}
                for color, pos in zip(assignment, positions)
            ]
            nearest = min(cubes, key=lambda cube: cube["center_m"][2])["name"]
            yield {
                "id": f"{seed}-{index:03d}-{side}",
                "pair": f"{seed}-{index:03d}", "question": question, "options": options,
                "cubes": cubes, "answer": "AB"[options.index(nearest)],
            }


def to_example(scene, image_path):
    scaffold = [
        "Camera-frame geometry. Origin at the camera; +X right, +Y down, +Z forward. Units are meters.",
        f"Pinhole camera intrinsics (fx, fy, cx, cy) = ({FOCAL}, {FOCAL}, {int(CENTER)}, {int(CENTER)}) pixels.",
    ]
    for cube in sorted(scene["cubes"], key=lambda item: item["name"]):
        xyz = ", ".join(f"{n:+.3f}" for n in cube["center_m"])
        scaffold.append(f"{cube['name'].capitalize()} cube center (X, Y, Z) = ({xyz}).")
    base = "<image>\n" + scene["question"]
    return {
        "student_messages": [{"role": "user", "content": base}],
        "teacher_messages": [{"role": "user", "content": base + "\n\n" + "\n".join(scaffold)}],
        "images": [image_path],
        "label": "",
    }


def dump_lines(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"geometry-data")
    parser.add_argument("--train-pairs", type=int, default=8)
    parser.add_argument("--eval-pairs", type=int, default=4)
    args = parser.parse_args()
    if min(args.train_pairs, args.eval_pairs) < 1:
        parser.error("Both splits require at least one pair")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/"images").mkdir()
    manifest = []
    for split, seed, count in (("train", 20270120, args.train_pairs), ("eval", 20270121, args.eval_pairs)):
        rows = []
        for scene in generate(seed, count):
            image_path = f"images/{scene['id']}.png"
            render(scene["cubes"]).save(out/image_path)
            manifest.append(dict(scene, split=split, image=image_path))
            rows.append(to_example(scene, image_path))
        dump_lines(out/f"{split}.jsonl", rows)
        if split == "train":
            dump_lines(out/"smoke.jsonl", rows[:2])
    (out/"manifest.json").write_text(json.dumps(
        {"camera": {"width": SIZE, "height": SIZE, "fx": FOCAL, "fy": FOCAL, "cx": CENTER, "cy": CENTER},
         "examples": manifest}, indent=2
    )+"\n", encoding="utf-8")
    print(f"{len(manifest)} scenes in {out}")


if __name__ == "__main__":
    main()
