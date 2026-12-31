"""Select a gray subtraction weight from NYU development only. No external metrics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
from phase86_report import ARMS, ORDERS, csv_rows, require, read, score, validate_pair

LAB = Path(__file__).resolve().parent
INPUT = LAB/"runs/phase86-01"
OUT = LAB/"runs/phase87-01"
GRID = tuple(i/10 for i in range(11))
EPS = 1e-8


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def decide(margin, fallback):
    require(math.isfinite(margin) and fallback in ("A","B"), "Invalid decision input")
    return fallback if abs(margin)<=EPS else "A" if margin>0 else "B"


def margin(row, strength):
    return row["rgb"]["margin"]-strength*row["gray"]["margin"]


def dev_rows():
    rows = {}
    for row,t in zip(csv_rows(INPUT/"scores.csv"),csv_rows(INPUT/"tokens.csv"),strict=True):
        if (row["arm"],row["group"]) != ("step512","dev"):
            continue
        key = (row["id"],row["order"])
        require(key not in rows and all(row[k]==t[k] for k in ("group","arm","id","order")),key)
        for v in ("rgb","gray"):
            row[v] = score(row,t,v)
        rows[key] = row
    ids = sorted({i for i,_ in rows})
    require(len(ids)==32 and len(rows)==64, "Expected 32 dev scenes")
    for i in ids:
        validate_pair(*(rows[i,o] for o in ORDERS))
    return {i:[rows[i,o] for o in ORDERS] for i in ids}


def select(pairs):
    grid = []
    require(pairs and all(len(pair)==2 and all((r["arm"],r["group"])==("step512","dev") for r in pair)
                          for pair in pairs.values()), "Only step512 development pairs allowed")
    for lam in GRID:
        values = [[decide(margin(r,lam),r["rgb_choice"])==r["gold"] for r in pair] for pair in pairs.values()]
        grid.append(dict(weight=lam,both=sum(map(all,values)),single=sum(map(sum,values))))
    winner = max(grid,key=lambda r:(r["both"],r["single"],-r["weight"]))
    return winner["weight"],grid


def protocol():
    dev = dev_rows()
    weight,grid = select(dev)
    loo = Counter()
    both = 0
    for i,pair in dev.items():
        lam,_ = select({k:v for k,v in dev.items() if k!=i})
        loo[str(lam)] += 1
        both += all(decide(margin(r,lam),r["rgb_choice"])==r["gold"] for r in pair)
    return dict(weight=weight, grid=grid, order=["max both","max individual","min weight"],
        selected_from="step512 NYU dev 32 scenes",loo_weights=dict(loo),loo_both=both,
        adapter=read(INPUT/"verified.json")["step512"],scores=sha(INPUT/"scores.csv"),tokens=sha(INPUT/"tokens.csv"),
        eps=EPS,ties="Keep generated RGB letter, also count both correct excluding tied decisions",
        arms=ARMS, fixed_controls=[0,1], primary="paired both correct, same weight for both arms",
        secondary="equal-weight average of object-aligned margins across two orders; tie uses original",
        fresh=dict(n=64,seed=87,exclude=["nyu-128","nyu-pilot"],source="NYU Depth V2 labeled",
            fallback="largest even count below 64 if fewer eligible scenes",
            challenge="remaining disjoint scenes, same two names and reversed nearest objects; unique scenes, greedy rare pairs first"),
        script_sha256=sha(Path(__file__)))


def verify():
    lock = read(OUT/"lock.json")
    require(json.loads(json.dumps(protocol()))==lock, "Selection changed after freeze")
    return lock


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    if args.check:
        result = verify()
    else:
        result = protocol()
        OUT.mkdir(exist_ok=False)
        with (OUT/"lock.json").open("x",encoding="utf-8",newline="\n") as f:
            json.dump(result,f,indent=2)
    print(result["weight"],result["grid"],result["loo_weights"],result["loo_both"])
