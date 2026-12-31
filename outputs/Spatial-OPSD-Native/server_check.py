"""Check the Linux GPU and import the entry points needed for the official smoke run."""
import argparse
import importlib
import json
import platform
import sys
from pathlib import Path

MODULES = (
    "torch", "transformers", "datasets", "ray", "sglang.srt.server_args",
    "sglang_router.launch_router", "safetensors", "torchdata", "peft", "wandb", "triton",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local Qwen3-VL-2B-Instruct checkpoint directory")
    args = parser.parse_args()
    stats = {"os": platform.system(), "python": platform.python_version(), "imports": {}, "errors": []}
    errors = stats["errors"]
    if stats["os"] != "Linux":
        errors.append("This preflight targets Linux")
    for name in MODULES:
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
        else:
            stats["imports"][name] = getattr(module, "__version__", "imported")
    if "torch" in stats["imports"]:
        import torch

        stats["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            device = torch.cuda.get_device_properties(0)
            stats.update(gpu=device.name, visible_devices=torch.cuda.device_count(),
                         memory_gib=round(device.total_memory/2**30, 2), bf16=torch.cuda.is_bf16_supported())
            if not stats["bf16"]:
                errors.append("The official smoke configuration requires BF16")
        else:
            errors.append("PyTorch cannot see a CUDA GPU")
    model = args.model.resolve()
    for name in ("config.json", "tokenizer.json", "preprocessor_config.json"):
        if not (model/name).is_file():
            errors.append(f"Missing model file: {name}")
    if not list(model.glob("model*.safetensors")):
        errors.append("No model*.safetensors files in the requested model directory")
    print(json.dumps(stats, indent=2))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
