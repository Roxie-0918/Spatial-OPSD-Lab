"""Exploratory rerun comparison only, locked T2 913 repeat at epoch one."""
import sys
import json
import time
from pathlib import Path
from phase916_report import manifests,score,ROOT as OLD,read,sha,require,verified,digit
from phase916_design import direct
ROOT=OLD.parent/"phase922-depth"
KEY="T2-913"


def run():
    from phase916_run import prepare,setup,generate,reload_adapter,set_adapter_mode,adapter_parameters,fingerprint,record,done
    import torch
    out=ROOT/"repeat"
    out.mkdir(exist_ok=True)
    from phase916_run import lock
    c=read(ROOT/"depth8.json")["checks"]["1"]
    lock(out/"protocol.json",dict(code=sha(Path(__file__)),test=sha(OLD/"test.json"),weights=c["weights"],
                                 previous=sha(OLD/(KEY+".csv")),source=sha(ROOT/"depth8.json")))
    if done(out,"repeat",c["weights"]):
        return
    groups,images=prepare()
    m,p,a=setup()
    reload_adapter(a,ROOT/"d8-e1.safetensors")
    set_adapter_mode(a,True)
    require(fingerprint(adapter_parameters(a))==c["weights"],"Adapter")
    jobs=[(f"{i}-{v}",im,direct(groups["test"][i])) for (i,v),im in images["test"].items()]
    start=time.monotonic()
    with torch.inference_mode():
        record(out,"repeat",c["weights"],generate(m,p,jobs,6),start)


def check():
    out=ROOT/"repeat"
    c=read(ROOT/"depth8.json")["checks"]["1"]
    require(read(out/"protocol.json")==dict(code=sha(Path(__file__)),test=sha(OLD/"test.json"),weights=c["weights"],
        previous=sha(OLD/(KEY+".csv")),source=sha(ROOT/"depth8.json")),"Source")
    new=verified(out,"repeat",c["weights"])
    old=verified(OLD,KEY,read(OLD/KEY/"train.json")["weights"])
    boards=manifests()[0]["test"]
    a=score(KEY,boards)
    b=[]
    require(len(new)==len(old)==480,"Length")
    for r,s in zip(old,new):
        require(r["id"]==s["id"] and r["image"]==s["image"],"Job drift")
    for i,t in enumerate(a):
        x,y=[digit(r["raw"],int(r["ended"])) for r in new[3*i:3*i+2]]
        b.append(int((x,y)==(t["gold"],t["new"])))
    report=dict(original=sum(r["both"] for r in a),repeat=sum(b),changed=sum(r["raw"]!=s["raw"] for r,s in zip(old,new)),
        changed_pairs=sum(r["both"]!=v for r,v in zip(a,b)),answers=480,groups=160)
    print(report)
    f=out/"summary.json"
    if "--check" not in sys.argv and not f.exists():
        f.write_text(json.dumps(report,indent=2),encoding="utf8")
    require(report==read(f),"Report")


if __name__=="__main__":
    if "--check" not in sys.argv:
        run()
    check()
