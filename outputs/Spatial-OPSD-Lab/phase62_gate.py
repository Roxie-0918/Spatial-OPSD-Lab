"""Static first-position importance weights computed from frozen train-only scores."""
import csv
import json
import math
from pathlib import Path

PROBE = Path(__file__).resolve().parent/"runs/phase61-nyu-01"
FACTOR = 4


def select(samples, train_sha, model, policy):
    info=json.loads((PROBE/"run.json").read_text(encoding="utf-8"))
    if train_sha!=info["train_sha256"] or Path(info["model"])!=model.resolve() or info["threshold"]!=0.1:
        raise ValueError("Frozen gate was measured on a different dataset, model or protocol")
    with (PROBE/"train.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    ids={Path(r["images"][0]).stem for r in samples}
    if len(ids)!=128 or len(rows)!=128 or {r["id"] for r in rows}!=ids:
        raise ValueError("Invalid gate IDs")
    if any(not math.isfinite(float(r[k])) for r in rows for k in ("reverse_kl","depth_support")):
        raise ValueError("Invalid score")
    mask=json.loads((PROBE/"depth-mask.json").read_text(encoding="utf-8"))
    if mask!={r["id"]:int(float(r["depth_support"])>=info["threshold"]) for r in rows}:
        raise ValueError("Stored depth mask disagrees with the probe")
    depth={k for k,v in mask.items() if v}
    ranked=sorted(rows,key=lambda r:(-float(r["reverse_kl"]),r["id"]))
    kl={r["id"] for r in ranked[:len(depth)]}
    chosen={"depth":depth, "kl":kl, "uniform":set()}[policy]
    return {k:(FACTOR if k in chosen else 1) for k in sorted(ids)}
