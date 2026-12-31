"""Compare first-position gradient alignment and greedy answers on NYU training scenes."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from phase61_probe import DATA, ROOT, prompts

LETTER = "Answer with the option letter only."
NAME = "Answer with the object name only."
ORDERS = (("student", "teacher"), ("student_swap", "both"))


def questions(sample, mode):
    source = prompts(sample)
    texts = {}
    for pair in ORDERS:
        for key in pair:
            q = source[key]
            if q.count(LETTER) != 1 or mode not in ("letter", "name", "plain"):
                raise ValueError("Invalid question or mode")
            if mode == "plain":
                if q.count("\nA. ") != 1 or q.count("\nB. ") != 1:
                    raise ValueError("Missing option prefix")
                q = q.replace("\nA. ", "\n- ").replace("\nB. ", "\n- ")
            texts[key] = q.replace(LETTER, NAME) if mode != "letter" else q
    return texts


def main():
    import torch
    import transformers
    from PIL import Image
    from train_nyu_opsd import (LORA, adapter_parameters, attach_adapters, build_inputs,
                                generate_response, load_base, read_split, reverse_kl,
                                save_json, set_adapter_mode)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("D:/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plain", action="store_true", help="Probe names with unlettered bullet points only")
    args = parser.parse_args()
    modes = ("plain",) if args.plain else ("letter", "name")
    samples = read_split("train", DATA)
    if len(samples) != 128 or len({s["images"][0] for s in samples}) != 128:
        raise ValueError("Expected 128 distinct training scenes")
    torch.manual_seed(42)
    model, proc = load_base(args.model)
    adapters = attach_adapters(model, **LORA)
    params = list(adapter_parameters(adapters).values())
    if {id(p) for p in params} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError("Unexpected trainable tensors")

    def fingerprint():
        return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in params)).hexdigest()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    initial = fingerprint()
    save_json(out/"config.json", dict(model=str(args.model.resolve()), seed=42, lora=LORA,
              initial_sha256=initial, torch=torch.__version__, transformers=transformers.__version__,
              device=torch.cuda.get_device_name(), modes=modes, letter=LETTER, name=NAME, max_new_tokens=12,
              train_sha256=hashlib.sha256((DATA/"train.jsonl").read_bytes()).hexdigest(),
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))

    def evaluate(text, image, student):
        set_adapter_mode(adapters, student)
        inputs = build_inputs(proc, model.device, image, text)
        with torch.no_grad():
            response, ended = generate_response(model, dict(inputs), 12)
            ids = response[0].tolist()
        with torch.set_grad_enabled(student):
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
            lp = logits.float().log_softmax(-1)
        if ids[0] != lp.argmax().item():
            raise ValueError("First token and rollout disagree")
        return lp, dict(text=proc.tokenizer.decode(ids, skip_special_tokens=True), ids=ids, eos=ended)

    def measure(texts, image):
        result, vectors = {}, []
        for order, (s, t) in zip(("orig", "swap"), ORDERS):
            target, teacher = evaluate(texts[t], image, False)
            pred, student = evaluate(texts[s], image, True)
            loss = reverse_kl(pred, target)
            grad = torch.autograd.grad(loss, params)
            vec = torch.cat([g.flatten() for g in grad]).double()
            if not torch.isfinite(vec).all() or not torch.isfinite(loss):
                raise ValueError("Nonfinite result")
            vectors.append(vec)
            result[order] = dict(student=student, teacher=teacher, kl=loss.item(), norm=vec.norm().item())
        a, b = vectors
        denom = a.norm()*b.norm()
        result["cosine"] = (a.dot(b)/denom).item() if denom.item() else None
        return result

    start = time.perf_counter()
    with (out/"raw.jsonl").open("x", encoding="utf-8") as f:
        for i, sample in enumerate(samples, 1):
            path, = sample["images"]
            image = Image.open(DATA/path).convert("RGB")
            row = dict(id=Path(path).stem)
            for mode in modes:
                row[mode] = measure(questions(sample, mode), image)
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            f.flush()
            if i == 1 or i % 8 == 0 or row["id"] == "nyu-0355":
                print(i, row["id"], [row[mode]["cosine"] for mode in modes],
                      round(time.perf_counter()-start, 1), flush=True)
    if initial != fingerprint():
        raise RuntimeError("Adapter changed during diagnostics")
    save_json(out/"verified.json", dict(rows=len(samples), unchanged=True,
              peak_gib=torch.cuda.max_memory_allocated()/2**30, seconds=time.perf_counter()-start))


if __name__ == "__main__":
    main()
