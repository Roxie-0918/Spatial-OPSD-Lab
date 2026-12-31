"""Re-score the frozen model audit at the A/B answer position. No GPU required."""
import csv,json,math,random,statistics,sys
from pathlib import Path
from collections import defaultdict
from probe import MODES,ROOT
from run import dump

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def interval(values):
    rng=random.Random(2026)
    n=len(values)
    boot=sorted(sum(rng.choices(values,k=n))/n for _ in range(4000))
    return [boot[100],boot[3899]]

def metrics(group):
    pairs=defaultdict(list)
    for x in group:
        pairs[x["split"],x["pair"]].append(x)
    for pair in pairs.values():
        assert len(pair)==2 and {r["gold"] for r in pair}=={"A","B"}
    def correct(r,m):
        return int(r[m]==r["gold"])
    def diff(m,b):
        return [sum(correct(x,m)-correct(x,b) for x in pair)/2 for pair in pairs.values()]
    ret=dict(questions=len(group),pairs=len(pairs))
    for m in MODES:
        ret[m]=dict(right=sum(correct(x,m) for x in group),
                both=sum(all(correct(x,m) for x in pair) for pair in pairs.values()),
                rescue=sum(correct(x,m)>correct(x,"normal") for x in group),
                harm=sum(correct(x,m)<correct(x,"normal") for x in group),
                changes=sum(x[m]!=x["normal"] for x in group),
                mean_gold_logodds_shift=statistics.mean(x[m+"_margin"]-x["normal_margin"] for x in group))
    for m,b in (("priv","normal"),("neutral","normal"),("priv","neutral"),("priv","wrong"),
                ("focus","normal"),("focus","focus_wrong"),("focus","priv")):
        d=diff(m,b)
        ret[m+"_vs_"+b]=dict(delta=statistics.mean(d),ci95=interval(d),
                 disagree=sum(r[m]!=r[b] for r in group),
                 first_only=sum(correct(r,m)>correct(r,b) for r in group),
                 second_only=sum(correct(r,m)<correct(r,b) for r in group))
    return ret

def analyze(out):
    meta=json.loads((out/"meta.json").read_text(encoding="utf-8"))
    raw=read(out/"probe.csv")
    assert len(raw)==meta["items"]*len(MODES)
    groups=defaultdict(dict)
    for row in raw:
        name=row["split"],row["id"]
        assert row["mode"] not in groups[name]
        groups[name][row["mode"]]=row
        a,b=float(row["logp_A"]),float(row["logp_B"])
        assert math.isfinite(a+b) and math.exp(a)+math.exp(b)<=1.00001
        assert row["pred"]=="AB"[int(b>a)]
    rows=[]
    for (split,sid),g in groups.items():
        assert set(g)==set(MODES)
        assert g["normal"]["text"]==g["gray"]["text"]
        for keys in [("priv","wrong","neutral"),("focus","focus_wrong")]:
            assert len({g[k]["n_tokens"] for k in keys})==1
        r={k:g["normal"][k] for k in ("split","id","pair","task","level","gold")}
        token=g["normal"]["pred"]
        r["fixed_token"]=token
        for m,v in g.items():
            assert v["gold"]==r["gold"]
            r[m]=v["pred"]
            r[m+"_logp"]=float(v["logp_"+token])
            r[m+"_margin"]=(float(v["logp_A"])-float(v["logp_B"]))*(1 if r["gold"]=="A" else -1)
        r["delta_vis_abs"]=abs(r["normal_logp"]-r["gray_logp"])
        r["delta_priv_abs"]=abs(r["priv_logp"]-r["normal_logp"])
        r["coord_sensitivity"]=abs(r["priv_logp"]-r["wrong_logp"])
        r["priv_effect"]=("unchanged" if r["normal"]==r["priv"] else
                          "rescued" if r["priv"]==r["gold"] else "harmed")
        rows.append(r)
    with (out/"paired.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result={}
    for name in meta["splits"]:
        sub=[r for r in rows if r["split"]==name]
        result[name]={"all":metrics(sub)}
        old=ROOT/"runs"/name/"predictions.csv"
        if old.exists():
            oldmap={(r["id"],r["mode"]):r["pred"] for r in read(old)}
            result[name]["prediction_diffs_vs_previous"]=sum(
                oldmap[(r["id"],m)]!=r[m] for r in sub for m in ("normal","gray","priv","wrong"))
        for task in sorted(set(r["task"] for r in sub)):
            result[name][task]=metrics([r for r in sub if r["task"]==task])
        print(name,{m:result[name]["all"][m]["right"] for m in MODES})
    dump(out/"metrics.json",result)
    if (ROOT/"probe_report.py").exists():
        from probe_report import publish
        publish(out)

if __name__=="__main__":
    analyze(Path(sys.argv[1]))
