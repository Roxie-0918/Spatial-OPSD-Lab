"""Frozen prompt interventions, disjoint glyphs and single-cell substitutions."""
import random
from phase910_design import (ROOT as PRIOR,SEEDS,R,LAB,old,endpoint,read,require,sha,plan as previous)

ROOT=R/"phase911-01"
KEYS=["base"]+["correction-"+s for s in SEEDS]
CONDITIONS=["route","size","start","both","coordinate"]
VIEWS=["original","target","outer","control"]
SPEC=dict(seed=91101,n=80,views=VIEWS,conditions=CONDITIONS,models=KEYS,
          primary="correction: both minus route on original + target both correct, average seeds within board",
          secondary="size, start, oracle endpoint, base, outer following, unrelated corner, all views",
          source="unused MNIST train glyphs, exclude all prior panels by pixel hash",
          boot=5000,boot_seed=91102,batch=10,max_tokens=6)


def excluded():
    prior=old().union(read(PRIOR/"manifest.json")["glyphs"])
    require(len(prior)==11400,"Prior split")
    return prior


def layouts():
    rng=random.Random(SPEC["seed"])
    for h in ["left","right"]:
        for v in ["up","down"]:
            for path in ([h,v],[v,h]):
                ds=rng.sample("0123456789",10)
                for j in range(10):
                    d=ds[j:]+ds[:j]
                    target=endpoint(5,path)
                    far=endpoint(5,path*2)
                    control=24-far
                    # Identical replacement digit in all interventions, absent in original.
                    # Three monitored digits appear only once each.
                    cells=rng.choices(d[4:],k=25)
                    for p,a in zip([target,far,control],d[:3],strict=True):
                        cells[p]=a
                    yield dict(moves=path,digits="".join(cells),new=d[3],target=target,outer=far,control=control)


def prompt(r,c):
    require(c in CONDITIONS,c)
    if c=="coordinate":
        y,x=divmod(r["target"],5)
        return (f"What handwritten digit is in row {y+1}, column {x+1} of the grid? Count rows from the top and columns "
                "from the left, starting at 1. Reply with the digit only.")
    size="The grid has 5 rows and 5 columns. " if c in ("size","both") else ""
    center=" (row 3, column 3)" if c in ("start","both") else ""
    return (size+f"Start at the center cell of the grid{center}. Move one cell "+
            ", then one cell ".join(r["moves"])+". What digit is in the final cell? Reply with the digit only.")


def plan():
    p=previous()
    require(read(PRIOR/"protocol.json")==p,"9.10 changed")
    return dict(spec=SPEC,weights={k:p["weights"][k] for k in KEYS},prior=sha(PRIOR/"protocol.json"),
                manifest=sha(ROOT/"manifest.json"),
                code={f:sha(LAB/f) for f in ("phase911_design.py","phase911_run.py","phase96_eval.py","phase95_data.py")})
