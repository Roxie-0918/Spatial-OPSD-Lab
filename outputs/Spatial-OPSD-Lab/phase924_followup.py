"""Explore first-token format failures without changing the original scores."""
from phase924_design import ROOT,SOURCE,strings,read,sha,require
from phase915_design import digit
from phase96_report import verified
from pathlib import Path
import sys
import json
OUT=ROOT/"long"


def run():
    import time
    import torch
    from phase921_run import prepare
    from phase916_run import generate,setup,select,lock,done,record
    boards,images=prepare()
    OUT.mkdir(exist_ok=True)
    lock(OUT/"protocol.json",dict(code=sha(Path(__file__)),source=sha(ROOT/"checks.json"),
        followup="base route_user, greedy up to 512, 9.14 EOS terminal digit; exploratory only"))
    m,p,a=setup()
    select(a,"base")
    for j in range(0,64,4):
        key=f"batch-{j}"
        if done(OUT,key,"base"):
            continue
        jobs=[(f"{i}-{v}",images[5][3*i+v],strings(boards[i],"route_user")[0]) for i in range(j,j+4) for v in range(2)]
        start=time.monotonic()
        with torch.inference_mode():
            rows=generate(m,p,jobs,512)
        record(OUT,key,"base",rows,start)


def check():
    p=read(OUT/"protocol.json")
    require(p["code"]==sha(Path(__file__)) and p["source"]==sha(ROOT/"checks.json"),"Source")
    boards=read(SOURCE/"manifest.json")["boards"]
    rows=sum((verified(OUT,f"batch-{j}","base") for j in range(0,64,4)),[])
    require(len(rows)==128,"Count")
    valid=hit=timeout=0
    for i,b in enumerate(boards):
        guesses=[]
        truncated=False
        for v in range(2):
            r=rows[2*i+v]
            require(r["id"]==f"{i}-{v}" and r["image"]==b["small"][v] and
                    0<=int(r["tokens"])<=512 and int(r["ended"])==int(int(r["tokens"])<512),"Invalid")
            guesses.append(digit(r["raw"],int(r["ended"])))
            truncated |= not int(r["ended"])
        timeout+=truncated
        valid+=None not in guesses
        hit+=guesses==[b["digits"][b["target"]],b["new"]]
    s=dict(total=64,parsed=valid,both=hit,timeout=timeout,other_invalid=64-valid-timeout)
    f=OUT/"summary.json"
    if "--check" not in sys.argv and not f.exists():
        f.write_text(json.dumps(s,indent=2),encoding="utf8")
    require(read(f)==s,"Summary")
    print(s)


if __name__=="__main__":
    if "--check" not in sys.argv:
        run()
    check()
