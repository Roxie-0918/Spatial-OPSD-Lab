"""Make a smoke-test copy of Spatial-OPSD with conservative SGLang backends."""

import argparse
import ast
import shutil
import tempfile
from pathlib import Path


REVISION = "f977e4ea2bd8f8c1c8f40f07af54e3ffa1efe111"
EDITS = {
    "kdflow/ray/rollout/rollout_actor.py": (
        '            "disable_custom_all_reduce": True,\n',
        '            "attention_backend": "triton",\n'
        '            "sampling_backend": "pytorch",\n'
        '            "disable_cuda_graph": True,\n',
    ),
    "kdflow/backend/sglang/sglang_engine.py": (
        "            disable_custom_all_reduce=True,\n",
        '            attention_backend="triton",\n'
        '            sampling_backend="pytorch",\n'
        "            disable_cuda_graph=True,\n",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original vendor/Spatial-OPSD directory")
    parser.add_argument("destination", type=Path, help="New directory for the smoke-test copy")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    destination = args.destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        parser.error("The destination must be a new directory outside the source tree")
    revision_file = source / "UPSTREAM_REVISION"
    if not revision_file.is_file() or revision_file.read_text().strip() != REVISION:
        parser.error(f"Expected the smoke bundle with official revision {REVISION}")

    patched_sources = {}
    for name, (anchor, options) in EDITS.items():
        current = (source / name).read_text(encoding="utf-8")
        if current.count(anchor) != 1 or options in current:
            parser.error(f"Unexpected or already patched source in {name}")
        updated = current.replace(anchor, anchor + options, 1)
        ast.parse(updated, filename=name)
        patched_sources[name] = updated

    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        copy_root = Path(temporary) / "vendor"
        shutil.copytree(source, copy_root, ignore=shutil.ignore_patterns("__pycache__"))
        for name, updated in patched_sources.items():
            (copy_root / name).write_text(updated, encoding="utf-8", newline="\n")
        for name in ("train_opsd.sh", "train_roundwise.sh"):
            script = copy_root / "scripts" / name
            script.write_bytes(script.read_bytes().replace(b"\r\n", b"\n"))
        copy_root.rename(destination)

    print(f"Prepared {destination}")
    print("SGLang rollout and teacher: triton attention, pytorch sampling, CUDA Graph disabled")


if __name__ == "__main__":
    main()
