"""Exploratory decomposition only. Does not rescore or tune the frozen parser."""
import json
from collections import Counter
from statistics import median
from phase915_report import analyze, boards_for, DEV, REPLAY, verified, interval
from phase915_design import require


def details():
    _,rr=analyze(DEV)
    raw=verified(DEV,"base","base")
    by_id={r["id"]:r for r in raw}
    out={}
    for mode in ["plan","whole","planned","direct","reason","wrong","oracle","tile"]:
        subset=[r for r in raw if r["id"].startswith(mode+"-")]
        counts=[int(r["tokens"]) for r in subset]
        out[mode]=dict(calls=len(counts),tokens=sum(counts),median=median(counts),
                       truncated=sum(int(r["ended"])==0 for r in subset))
    reasons=Counter()
    for r in rr:
        if r["reason"]:
            reasons["pass"]+=1
        elif any(not int(by_id[f"reason-{r['id']}-{v}"]["ended"]) for v in (0,1)):
            reasons["no_eos"]+=1
        elif not (r["reason_0"] and r["reason_1"]):
            reasons["unparsed"]+=1
        else:
            reasons["wrong"]+=1
    def singleton(b):
        d=b["digits"]
        return sum(d.count(d[j])==d.count(d[24-j])==1 for j in range(12))
    overlap={root.name:dict(Counter(singleton(b) for b in boards_for(root))) for root in [REPLAY,DEV]}
    comparisons={}
    for a,b in [("reason","direct"),("planned","reason"),("planned","whole"),("tile","oracle")]:
        comparisons[a+"-"+b]=dict(gain=sum(r[a]>r[b] for r in rr),loss=sum(r[a]<r[b] for r in rr),
                                   effect=interval([[r] for r in rr],a,b))
    return dict(tokens=out,reason_pairs=dict(reasons),symmetric_singleton_pairs=overlap,contrasts=comparisons)


def controls():
    _,rows=analyze(REPLAY)
    groups={}
    for r in rows:
        arm=r["model"].split("-")[0]
        groups.setdefault(arm,{}).setdefault(r["id"],[]).append(r)
    effects={}
    for a,b in [("uniform","base"),("inverse","uniform"),("correction","uniform"),("correction","inverse")]:
        by_board=[]
        for i,aa in groups[a].items():
            bb=groups[b][i]
            from statistics import mean
            by_board.append([dict(length=aa[0]["length"],inner=aa[0]["inner"],zero=0,
                                  **{k:mean(t[k] for t in aa)-mean(t[k] for t in bb)
                                     for k in ("plan_ok","direct","whole","planned","oracle","tile")})])
        effects[a+"-"+b]={k:interval(by_board,k,"zero") for k in ("plan_ok","direct","whole","planned","oracle","tile")}
    return effects


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    for root,fn in [(DEV,details),(REPLAY,controls)]:
        value=fn()
        path=root/"exploratory.json"
        data=(json.dumps(value,indent=2)+"\n").encode()
        if not args.check and not path.exists():
            path.write_bytes(data)
        require(path.read_bytes()==data,str(path))
        print(root.name,"verified exploratory diagnostics")
