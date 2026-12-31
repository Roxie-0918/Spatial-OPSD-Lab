"""Recompute reported counts with the Python standard library. No GPU or images."""
import csv
import json
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent/"runs/phase68-01"


def rows(name,n):
    with (root/name).open(encoding="utf-8-sig",newline="") as f:
        data=list(csv.DictReader(f))
    if len(data)!=n:
        raise ValueError(name)
    return data


def check(value,ref):
    if value!=ref:
        raise ValueError((value,ref))


def main():
    info=json.loads((root/"summary.json").read_text(encoding="utf-8"))
    ext=json.loads((root/"external/summary.json").read_text(encoding="utf-8"))
    pairs=rows("pairs.csv",256)
    answers=rows("scores.csv",960)
    external=rows("external/scores.csv",792)
    for arm in ("base","ordinary","pcgrad"):
        if arm!="base":
            group=[r for r in pairs if r["arm"]==arm]
            check(len(group),128)
            for key,cond in (("before",lambda r:float(r["cos_before"])<0),
                             ("after",lambda r:float(r["cos_after"])<0),
                             ("aligned",lambda r:min(float(r["step_a"]),float(r["step_b"]))>0)):
                check(sum(map(cond,group)),info["train"][arm][key])
                check(sum(cond(r) for r in group if int(r["stable_opportunity"])),info["stable_pairs"][arm][key])
        for split,n in (("train",128),("dev",32)):
            records=[r for r in answers if r["arm"]==arm and r["split"]==split]
            by={(r["id"],r["order"]):r["gold"]==r["predicted"] for r in records}
            check(len(records),2*n)
            check(len(by),2*n)
            ids={k for k,o in by}
            check(len(ids),n)
            both=sum(by[k,"orig"] and by[k,"swap"] for k in ids)
            s=info["scores"][split][arm]
            check(both,s["both"])
            check(round(mean(float(r["kl"]) for r in records),9),round(s["mean_kl"],9))
        sets={}
        for g,n in (("nyu",16),("blink",124),("blink_ba",124)):
            a=[r for r in external if r["arm"]==arm and r["group"]==g]
            check(len(a),n)
            check(len({r["id"] for r in a}),n)
            sets[g]={r["id"] for r in a if r["choice"]==r["gold"]}
            check(len(sets[g]),ext[arm][g]["correct"])
        check(len(sets["blink"]&sets["blink_ba"]),ext[arm]["both"]["correct"])
        print(arm,"NYU dev",info["scores"]["dev"][arm]["both"],"NYU holdout",len(sets["nyu"]),
              "BLINK",len(sets["blink"]),"BLINK both",ext[arm]["both"]["correct"])
    print("All checks passed")


if __name__=="__main__":
    main()
