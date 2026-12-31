"""Separate text planning, reading a central grid, and reading one cell."""
import re
from phase911_design import (ROOT as PREV,KEYS,R,LAB,read,sha,require,endpoint,plan as prior,layouts)
ROOT=R/"phase912-01"
VIEWS=("original","target")
OCR="What handwritten digit is shown? Reply with the digit only."
SPEC=dict(models=KEYS,views=list(VIEWS),planner="text only, 1-based row,column, no retry",
          compare="same 80 groups as 9.11, central 3x3 vs intact 5x5 on the original route prompt",
          other="tool crop at predicted cell vs true endpoint OCR; one answer per route for text planning",
          plan_tokens=12,visual_tokens=6,visual_batch=10,ocr=OCR,bootstrap_seed=91202,replicates=5000)


def paths():
    opposite={"up":"down","down":"up","left":"right","right":"left"}
    for i,r in enumerate(list(layouts())[::10]):
        u,v=r["moves"]
        for task,moves in [("short",[u,v]),("side",[u,v,opposite[u]]),
                           ("detour",[opposite[u],v,u,u]),("outer",[u,v,u,v])]:
            yield f"{task}-{i}",moves


def question(moves):
    return ("A grid has 5 rows and 5 columns. Rows increase from top to bottom, columns from left to right. "
            "Both start at 1. Start at row 3, column 3. Move one cell "+", then one cell ".join(moves)+
            ". What is the final row and column? Reply with two integers in row,column order separated by a comma only.")


def parse(raw):
    m=re.fullmatch(r"([1-5])\s*,\s*([1-5])",raw.strip())
    if not m:
        return None
    return 5*(int(m[1])-1)+int(m[2])-1


def plan():
    p=prior()
    require(p==read(PREV/"protocol.json"),"9.11 protocol")
    return dict(spec=SPEC,prior=sha(PREV/"protocol.json"),weights=p["weights"],
                prompts={k:question(moves) for k,moves in paths()},
                code={f:sha(LAB/f) for f in ("phase912_design.py","phase912_run.py","phase911_run.py")})
