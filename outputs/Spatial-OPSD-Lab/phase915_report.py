"""Independent standard-library scoring for the 9.15 matched readers."""
from collections import defaultdict
from statistics import mean
import random
import json
import sys
from phase915_design import (REPLAY, DEV, OLD, KEYS, read, sha, require, layouts, used, inner,
                             protocol, tasks, positions, source, digit, verified, SEEDS)
from phase96_report import csv_text
from phase914_report import panel


def boards_for(root):
    require(read(root/"protocol.json")==protocol(root), "Protocol drift")
    if root==REPLAY:
        return panel()
    d=read(root/"manifest.json")
    require(len(d["glyphs"])==len(set(d["glyphs"]))==48*27 and not used().intersection(d["glyphs"]), "Overlap")
    for b, expected in zip(d["boards"],layouts(),strict=True):
        require(all(b[k]==v for k,v in expected.items()),"Layout")
        require(len(set(b["images"]))==len(b["images"])==3,"Duplicate view")
        a,t,c=b["crops"]
        for view,j in ((t,b["target"]),(c,24-b["target"])):
            require(len(a)==len(view)==25 and [h for h in range(25) if a[h]!=view[h]]==[j],"Single edit")
    return d["boards"]


def score(root, k, boards):
    replay=root==REPLAY
    reuse=replay and k in KEYS
    spec=protocol(root)
    rows=verified(root,k,spec["weights"][k])
    if reuse:
        rows += [r for r in source(k) if not r["id"].startswith("opposite-")]
    data={r["id"]:r for r in rows}
    require(len(rows)==len(data), "Duplicate job")
    pos=positions(rows,len(boards))
    def take(key,im,limit):
        r=data.pop(key)
        n=int(r["tokens"])
        require(0<=n<=limit and int(r["ended"])==int(n<limit) and r["image"]==im,key)
        return digit(r["raw"],n<limit) or ""
    for i in range(len(boards)):
        take(f"plan-{i}","",spec["planner"])
    guesses=defaultdict(str)
    modes=["direct","whole","planned","oracle","tile"]+([] if replay else ["wrong","reason"])
    for mode,i,v,j,q in tasks(boards,pos,replay,False):
        im=boards[i]["crops"][v][j] if mode in ("planned","tile","wrong") else boards[i]["images"][v]
        guesses[mode,i,v]=take(f"{mode}-{i}-{v}",im,spec.get(mode,spec["read"]))
    require(not data,"Extra rows")
    result=[]
    for i,b in enumerate(boards):
        j=b["target"]
        pred=pos[i]
        gold=b["digits"][j]
        row=dict(model=k,id=i,length=len(b["moves"]),inner=int(inner(j)),target=j,
                 predicted=pred if pred is not None else "",valid=int(pred is not None),
                 plan_ok=int(pred==j),gold=gold,new=b["new"])
        for mode in modes:
            x,y,c=[guesses[mode,i,v] for v in range(3)]
            row[mode]=int((x,y)==(gold,b["new"]))
            row[mode+"_0"],row[mode+"_1"]=x,y
            if not replay and mode not in ("wrong","reason"):
                row[mode+"_2"]=c
                row[mode+"_all"]=int(row[mode] and c==gold)
        if not replay:
            row["wrong_read"]=int(row["wrong_0"]==row["wrong_1"]==b["digits"][24-j])
        row["wrong_selected_read"]=int(pred is not None and pred!=j and
            row["planned_0"]==row["planned_1"]==b["digits"][pred])
        result.append(row)
    return result


def interval(rows, a, b, seed=91503, rounds=5000):
    strata=defaultdict(list)
    for group in rows:
        r=group[0]
        strata[r["length"],r["inner"]].append(mean(t[a]-t[b] for t in group))
    rng=random.Random(seed)
    samples=sorted(sum(sum(rng.choices(z,k=len(z))) for z in strata.values()) for _ in range(rounds))
    return [round(100*v/len(rows),2) for v in (sum(map(sum,strata.values())),samples[124],samples[4874])]


def analyze(root, keys=None):
    boards=boards_for(root)
    keys=keys or protocol(root)["models"]
    data={k:score(root,k,boards) for k in keys}
    summaries={}
    for arm in dict.fromkeys(k.split("-")[0] for k in keys):
        models=[k for k in keys if k.split("-")[0]==arm]
        groups=list(zip(*(data[k] for k in models),strict=True))
        rows=sum((data[k] for k in models),[])
        fields=["valid","plan_ok","direct","whole","planned","oracle","tile","wrong_selected_read"]
        if root==DEV:
            fields+=["reason","wrong","wrong_read","direct_all","whole_all","planned_all","oracle_all","tile_all"]
        def stats(rr):
            return {f:sum(t[f] for t in rr) for f in fields} | {"n":len(rr)}
        summaries[arm]=dict(total=stats(rows),inner=stats([t for t in rows if t["inner"]]),
                            correct_location=stats([t for t in rows if t["plan_ok"]]),
                            contrasts={a+"-"+b:interval(groups,a,b) for a,b in
                                       [("planned","whole"),("tile","oracle"),("tile","planned"),("whole","direct")]})
    return summaries,sum(data.values(),[])


def report(root,check):
    stats,rows=analyze(root)
    lines=["# Phase 9.15　"+("旧图复查" if root==REPLAY else "新开发图")+"上的整图与裁图读数","",
           "表 1　每列为成功组数。原图和仅换目标格的图均答对才算成功。无效规划留在分母。多种子行按图与种子组合计数。","",
           "|模型|组合数|可解析|定位对|整图直答|预测行列整图|预测裁图|真行列整图|真位置裁图|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,s in stats.items():
        lines.append("|"+k+"|"+"|".join(str(s["total"][f]) for f in
                     ("n","valid","plan_ok","direct","whole","planned","oracle","tile"))+"|")
    lines+=["","表 2　两图正确率差值及 95% 区间，单位为百分点。先在同图内平均种子，再按路径长度和内外圈分层配对重采样 5,000 次。","",
            "|模型|预测裁图减预测行列整图|真位置裁图减真行列整图|真位置裁图减预测裁图|","|---|---:|---:|---:|"]
    for k,s in stats.items():
        lines.append("|"+k+"|"+"|".join(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" for d,lo,hi in s["contrasts"].values()
                     if False)+"|") if False else None
        parts=[s["contrasts"][f] for f in ("planned-whole","tile-oracle","tile-planned")]
        lines.append("|"+k+"|"+"|".join(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" for d,lo,hi in parts)+"|")
    if root==DEV:
        t=stats["base"]["total"]
        lines+=["",f"基座整图显式规划后两图正确 {t['reason']}/48。错位裁图两次读对干扰格 {t['wrong_read']}/48，任务两图成功 {t['wrong']}/48。",
                f"加上换干扰格仍正确的要求，整图直答、预测行列整图、预测裁图分别为 {t['direct_all']}、{t['whole_all']}、{t['planned_all']} 组。"]
    lines+=["","两种预测读数共享一次文字规划。裁图条件包含程序选区、背景删除和放大，不能单独归因于分辨率。真位置仅供诊断。结果用于开发，未经独立留出确认。","",
            "[逐图记录](per_group.csv) · [分层统计](summary.json) · [协议](protocol.json)",""]
    for name,content in {"summary.json":json.dumps(stats,indent=2)+"\n","per_group.csv":csv_text(rows),
                         "report.md":"\n".join(lines)}.items():
        path=root/name
        if not check and not path.exists():
            path.write_bytes(content.encode())
        require(path.read_bytes()==content.encode(),name)
    print(root.name,"verified",stats["base"]["contrasts"])


if __name__=="__main__":
    for root in (DEV,REPLAY):
        report(root,"--check" in sys.argv)
