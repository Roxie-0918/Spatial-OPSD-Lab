"""Post-fit diagnostics only. Teacher confidence, input aliasing, and paired reader errors."""
import json
from collections import Counter
from statistics import mean
from phase916_report import manifests, training, audit_plan, analyze, ROOT, read, layouts, require
from phase99_audit import TRAIN, ROOT as GATE, train_labels


def diagnose():
    _,g=manifests()
    group=g["train"]
    training(group)
    selected,pos=audit_plan(group)
    post=read(GATE/"posthoc.json")
    by_id=train_labels(read(TRAIN/"split.json")["train"],post)
    code={r["gold"]:by_id[r["id"]] for r in post["labels"]}
    teachers=read(ROOT/"teacher.json")
    designs=list(layouts("train",group))
    wrong=[]
    stats={}
    for arm in ("T0","T1","T2","T3"):
        buckets={"correct_location":[],"wrong_location":[]}
        for n,i in enumerate(selected):
            b=designs[i]
            j=b["target"]
            z=j if arm in ("T0","T3") else pos[i]
            t,u=[r["teachers"][arm] for r in teachers[2*n:2*n+2]]
            a,c=t["token"],u["token"]
            gold,edited=code[b["digits"][j]],code[b["new"]]
            entry=dict(both=int((a,c)==(gold,edited)),single=(int(a==gold)+int(c==edited))/2,
                       change=int(a!=c),min_confidence=min(t["confidence"],u["confidence"]),
                       repeated_input=int(t["image"]==u["image"]))
            buckets["correct_location" if z==j else "wrong_location"].append(entry)
            if arm=="T2" and z!=j:
                wrong.append(dict(id=i,target=j,predicted=z,selected_digit=b["digits"][z],
                    both_read_selected=a==c==code[b["digits"][z]],**entry))
        stats[arm]={k:dict(n=len(v),both=sum(r["both"] for r in v),single=mean(r["single"] for r in v),
                    changed=sum(r["change"] for r in v),same_input=sum(r["repeated_input"] for r in v),
                    confidence_over_99=sum(r["min_confidence"]>0.99 for r in v)) for k,v in buckets.items() if v}
    return dict(counts=stats,wrong_crops=wrong)


def response_changes():
    _,_,rows=analyze()
    by_id={(r["model"],r["id"]):r for r in rows}
    result={}
    for seed in ("913","916","917"):
        delta=Counter()
        for i in range(160):
            a=by_id["T2-"+seed,i]
            b=by_id["T1-"+seed,i]
            delta["gain"]+=a["both"]>b["both"]
            delta["loss"]+=a["both"]<b["both"]
            delta["different_original"]+=a["original"]!=b["original"]
            delta["different_edited"]+=a["edited"]!=b["edited"]
            delta["different_control"]+=a["control"]!=b["control"]
        result[seed]=dict(delta)
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(dict(teacher=diagnose(),students=response_changes()),indent=2).encode()+b"\n"
    path=ROOT/"exploratory.json"
    if not args.check and not path.exists():
        path.write_bytes(data)
    require(path.read_bytes()==data,str(path))
    print("9.16 exploratory diagnostics verified")
