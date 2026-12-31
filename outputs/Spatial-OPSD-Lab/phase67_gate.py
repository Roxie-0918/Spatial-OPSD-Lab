"""Freeze two label-free selections and align their repeated training schedules."""
import csv
import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"runs/nyu-128"
PROBE = ROOT/"runs/phase61-nyu-01"
BASE = ROOT/"runs/phase66-01"
ARMS = ("gate","kl")
SUPPORT = .10


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decision(row):
    # Phase 6.1 has already mapped the aligned swap back to original object A.
    original, swapped, wrong = (float(row[k]) for k in ("teacher_pa","both_pa","wrong_pa"))
    if not all(0 <= p <= 1 for p in (original,swapped,wrong)):
        raise ValueError("Invalid probability")
    stable = (original-.5)*(swapped-.5)>0
    support = (original-wrong)*(1 if original>.5 else -1 if original<.5 else 0)
    return dict(stable=stable, support=support, keep=stable and support>=SUPPORT)


def schedules(groups,seed,budget=128):
    a,b=(set(groups[m]) for m in ARMS)
    if not 4<=len(a)==len(b) or len(a)%4 or budget%4:
        raise ValueError("Use equal pools in full batches of four scenes")
    rng=random.Random(seed)
    # The same questions occupy the same slots, including in the last partial pass.
    common=sorted(a & b)
    left,right=sorted(a-b),sorted(b-a)
    rng.shuffle(right)
    slots=[(k,k) for k in common]+list(zip(left,right,strict=True))
    sequence=[]
    while len(sequence)<budget:
        rng.shuffle(slots)
        sequence.extend(slots)
    return {arm:[pair[i] for pair in sequence[:budget]] for i,arm in enumerate(ARMS)}


def freeze():
    cfg=read(BASE/"config.json")
    info=read(PROBE/"run.json")
    src=PROBE/"train.csv"
    if (sha(DATA/"train.jsonl")!=cfg["train_sha256"] or info["threshold"]!=SUPPORT or
            any(info[k]!=cfg[k] for k in ("train_sha256","model","torch","transformers"))):
        raise ValueError("Frozen teacher or training data mismatch")
    with src.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    ids={Path(json.loads(s)["images"][0]).stem for s in (DATA/"train.jsonl").read_text(encoding="utf-8").splitlines()}
    if len(ids)!=128 or len(rows)!=128 or {r["id"] for r in rows}!=ids:
        raise ValueError("Incomplete training probes")
    scores={}
    for r in rows:
        d=decision(r)
        kl=float(r["reverse_kl"])
        if not math.isfinite(kl) or not math.isclose(d["support"],float(r["depth_support"]),abs_tol=1e-9):
            raise ValueError("Invalid frozen score")
        scores[r["id"]]=dict(d,kl=kl)
    gate=sorted(k for k,d in scores.items() if d["keep"])
    ranked=sorted(ids,key=lambda k:(-scores[k]["kl"],k))
    groups=dict(gate=gate,kl=sorted(ranked[:len(gate)]))
    return dict(groups=groups,schedule=schedules(groups,cfg["seed"]),scores=scores,
                threshold=SUPPORT,source_sha256=sha(src),gate_script_sha256=sha(Path(__file__)))
