"""Matched predicted location, two readers. No model dependencies."""
import itertools
import random
from phase914_design import (ROOT as OLD, KEYS, R, LAB, read, sha, require, prior_glyphs,
                             digit, normalize, direct, question, OCR, endpoint)
from phase96_report import verified
from phase99_design import SEEDS, folder

REPLAY = R/"phase915-replay"
DEV = R/"phase915-dev"
EXTRA = [arm+"-"+s for arm in ("uniform", "inverse") for s in SEEDS]
FILES = ["phase915_design.py", "phase915_run.py", "phase915_report.py", "phase914_run.py",
         "phase914_design.py", "phase913_replay.py", "phase913_design.py", "phase912_design.py",
         "phase912_run.py", "phase96_eval.py", "phase94_grids.py", "phase95_data.py"]
MODES = ("whole", "planned", "oracle", "tile", "wrong", "direct", "reason")


def locate(j):
    require(0 <= j < 25, "Invalid query")
    return (f"What handwritten digit is in row {j//5+1}, column {j%5+1} of the grid? "
            "Count rows from the top and columns from the left, starting at 1. Reply with the digit only.")


def reason(moves):
    return (question(moves).split(" What is the final")[0] +
            " Work out the final row and column step by step, then read the digit in that cell. "
            "On the last line output only that digit.")


def prompt(mode, moves, pos):
    if mode in ("whole", "oracle"):
        return locate(pos)
    if mode == "reason":
        return reason(moves)
    if mode == "direct":
        return direct(moves)
    return OCR


def inner(j):
    return max(abs(j//5-2), abs(j%5-2)) == 1


def used():
    keys = prior_glyphs() | set(read(OLD/"manifest.json")["glyphs"])
    require(len(keys) == 14312, "Prior glyphs")
    return keys


def routes(seed, n, excluded):
    """Equal counts per length and ring. Endpoints balanced within each stratum."""
    rng = random.Random(seed)
    require(n % 16 == 0, "Balance")
    result = []
    for length in (5, 6):
        bins = {}
        for moves in itertools.product(("up","down","left","right"), repeat=length):
            if len(set(moves)) < 3 or moves in excluded:
                continue
            try:
                j = endpoint(5, moves)
            except ValueError:
                continue
            if j != 12:
                bins.setdefault(j, []).append(moves)
        require(len(bins) == 12, "Endpoint support")
        for ring in (True, False):
            targets = [j for j in sorted(bins) if inner(j) == ring]
            rng.shuffle(targets)
            q, r = divmod(n//4, len(targets))
            for k, j in enumerate(targets):
                result.extend(rng.sample(bins[j], q + (k < r)))
    rng.shuffle(result)
    require(len(set(result)) == n, "Repeated route")
    return result


def layouts():
    old = {tuple(b["moves"]) for b in read(OLD/"manifest.json")["boards"]}
    rng = random.Random(91502)
    for path in routes(91501, 48, old):
        digits = "".join(rng.choices("0123456789", k=25))
        j = endpoint(5, path)
        other = 24-j
        yield dict(moves=list(path), target=j, digits=digits,
                   new=rng.choice("0123456789".replace(digits[j], "")),
                   control=rng.choice("0123456789".replace(digits[other], "")))


def protocol(root):
    replay = root == REPLAY
    models = list(KEYS)+EXTRA if replay else ["base"]
    return dict(panel="replay" if replay else "development", models=models,
                weights={k:"base" if k=="base" else read(folder(k)/"train.json")["weights"] for k in models},
                source=sha(OLD/"protocol.json"), manifest=sha((OLD if replay else root)/"manifest.json"),
                reused={k:sha(OLD/(k+".csv")) for k in KEYS} if replay else {},
                code={f:sha(LAB/f) for f in FILES},
                primary="base planned minus whole, both original and target edit correct, all boards",
                secondary="oracle tile minus oracle whole, paired reader diagnostics, prompt controls",
                invalid="no fallback; score both predicted readers as failures",
                planner=512, reason=512, direct=512, read=6, batch=8, bootstrap=5000, seed=91503,
                strata="length x inner/outer, boards paired; seeds averaged within board",
                policy="9.14 terminal parser and EOS; dev only; no selection on a test panel")


def source(k):
    return verified(OLD, k, read(OLD/"protocol.json")["weights"][k])


def positions(rows, n):
    plans = {r["id"]:r for r in rows if r["id"].startswith("plan-")}
    require(len(plans)==n, "Missing plan")
    return [normalize(r["raw"], int(r["ended"])) for i in range(n) for r in [plans[f"plan-{i}"]]]


def tasks(boards, pos, replay, reuse):
    for mode in MODES:
        if reuse and mode in ("planned", "direct"):
            continue
        if replay and (mode=="reason" or mode=="wrong"):
            continue
        for i, b in enumerate(boards):
            j = pos[i] if mode in ("whole","planned") else None
            if mode in ("whole","planned") and j is None:
                continue
            if mode in ("tile","oracle"):
                j = b["target"]
            if mode=="wrong":
                j = 24-b["target"]
            for v in range(2 if replay or mode in ("wrong","reason") else 3):
                yield mode, i, v, j, prompt(mode, b["moves"], j)
