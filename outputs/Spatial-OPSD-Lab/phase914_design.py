"""Fresh long-route confirmation. Fix the Unicode parser before drawing any new trials."""
import itertools
import random
import re
from phase913_design import ROOT as PREV,KEYS,read,sha,require,endpoint
from phase913_replay import normalize,replay_plan
from phase912_design import question,OCR
from phase911_design import R,LAB,ROOT as PANEL,excluded

ROOT=R/"phase914-01"
SPEC=dict(seed=91401,n=32,models=KEYS,steps=[5,6],batch=8,planner_tokens=512,direct_tokens=512,
          ocr_tokens=6,ocr=OCR,bootstrap_seed=91402,replicates=5000,
          primary="correction: planned crop minus direct whole-image, both original and edited correct",
          other="opposite-cell negative control, planner success, base, length, strict direct",
          scoring="EOS and last line only for planning and direct. Invalid and missing reads are wrong.",
          transfer="fixed terminal parser; 16 unseen five-step and 16 unseen six-step routes, 32 new boards")


def prior_glyphs():
    g=excluded().union(read(PANEL/"manifest.json")["glyphs"])
    require(len(g)==13480,"Earlier panels")
    return g


def layouts():
    rng=random.Random(SPEC["seed"])
    dirs=("up","down","left","right")
    for length in SPEC["steps"]:
        bins={}
        for path in itertools.product(dirs,repeat=length):
            if len(set(path))<3:
                continue
            try:
                end=endpoint(5,path)
            except ValueError:
                continue
            if end!=12:
                bins.setdefault(end,[]).append(path)
        require(len(bins)==12,"Endpoint coverage")
        # One route per non-central feasible endpoint, four more for inner positions.
        more=[7,11,13,17] if length==5 else [6,8,16,18]
        routes=[list(m) for end in sorted(bins) for m in rng.sample(bins[end],1+int(end in more))]
        rng.shuffle(routes)
        for moves in routes:
            pos=endpoint(5,moves)
            s=rng.sample("0123456789",10)
            cells=rng.choices(s[3:],k=25)
            cells[pos]=s[0]
            cells[24-pos]=s[1]
            yield dict(moves=moves,target=pos,digits="".join(cells),new=s[2])


def direct(moves):
    return ("Start at the center cell of the grid. Move one cell "+", then one cell ".join(moves)+
            ". What digit is in the final cell? Reply with the digit only.")


def digit(raw,ended):
    if not ended or not raw.strip():
        return None
    last=raw.strip().splitlines()[-1].strip().removeprefix("✅").strip()
    last=re.sub(r"[\x60*$]","",last).strip()
    last=re.sub(r"^(?:the\s+)?(?:final\s+)?(?:answer|digit)(?:\s+is)?\s*[:=]?\s*","",last,flags=re.I)
    last=last.rstrip(". ").strip()
    if last.startswith("\\boxed{") and last.endswith("}"):
        last=last[7:-1].strip()
    return last if re.fullmatch("[0-9]",last) else None


def plan():
    require(read(PREV/"replay.json")==replay_plan(),"Parser changed")
    return dict(spec=SPEC,prior=sha(PREV/"replay.json"),weights=read(PREV/"protocol.json")["weights"],
                manifest=sha(ROOT/"manifest.json"),
                code={f:sha(LAB/f) for f in ("phase914_design.py","phase914_run.py","phase913_replay.py",
                                            "phase913_design.py","phase912_design.py","phase912_run.py")})
