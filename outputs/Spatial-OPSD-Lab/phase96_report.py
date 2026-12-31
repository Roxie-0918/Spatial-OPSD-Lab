"""Offline verification of single-cell replacements. Only the Python standard library."""
import argparse
import json
import random
from collections import Counter,defaultdict
from statistics import mean
from phase9_report import LAB,R,TRAIN,SEEDS,read,sha,require,csv_rows,csv_text
from phase95_audit import prior

ROOT=R/"phase96-01"
KEYS=["base"]+[a+"-"+s for s in SEEDS for a in ("original","dual")]
LABELS={"base":"基座","original":"同对同序","dual":"每图双序"}
VIEWS=("original","target","row","column","opposite")
CORNERS=(0,2,6,8)


def panels():
    plan=read(ROOT/"protocol.json")
    require(plan["models"]==KEYS and plan["views"]==list(VIEWS) and plan["bootstrap"]==5000 and plan["seed"]==9612,"Plan")
    for f,h in plan["code"].items():
        require(sha(LAB/f)==h,f)
    pools=list(read(TRAIN/"split.json")["glyphs"].values())+[read(R/"phase92-01/split.json")["new_glyphs"],
           read(R/"phase93-01/split.json")["glyphs"],read(R/"phase94-01/manifest.json")["glyphs"],
           read(R/"phase94-01/confirm-plan.json")["glyphs"],read(R/"phase95-01/train-split.json")["new_glyphs"],
           read(R/"phase95-01/test.json")["glyphs"]]
    result={}
    images=set()
    for name,n,seed in (("confirm",80,9601),("dev",40,9701),("test",80,9801)):
        file=ROOT/(name+".json")
        require(sha(file)==plan["panels"][name],name)
        d=read(file)
        require(len(d["records"])==n and len(d["glyphs"])==n*10 and d["seed"]==seed,name)
        pools.append(d["glyphs"])
        rng=random.Random(seed)
        for i,r in enumerate(d["records"]):
            if i%10==0:
                digits=rng.sample(range(10),10)
                shifts=rng.sample(range(10),10)
            j=shifts[i%10]
            pos=CORNERS[i*4//n]
            require(r["id"]==i and r["grid"]+r["new"]=="".join(map(str,digits[j:]+digits[:j])) and
                    r["places"]==[pos,pos//3*3+2-pos%3,6-pos//3*3+pos%3,8-pos],i)
            images.update(r["images"])
        result[name]=d["records"]
    require(len(images)==1000 and sum(map(len,pools))==len(set().union(*pools))==9200,"Overlapping glyphs/images")
    return result


def source(key):
    if key=="base":
        return key
    arm,seed=key.split("-")
    return read((prior(seed) if arm=="original" else R/"phase93-01"/seed)/"train.json")["weights"]


def verified(folder,key,w):
    f=folder/(key+".csv")
    meta=read(f.with_suffix(".json"))
    require(meta["weights"]==w and meta["protocol"]==sha(folder/"protocol.json") and meta["csv"]==sha(f),key)
    return csv_rows(f)


def score(r,answers):
    ref=answers["original"]
    gold=r["grid"][r["places"][0]]
    out=dict(hit=int(ref==gold))
    for v,j in zip(VIEWS[1:],r["places"],strict=True):
        if v in answers:
            out[v]=int(ref==r["grid"][j] and answers[v]==r["new"])
            out["change_"+v]=int(ref!=answers[v])
            if v!="target":
                out["retain_"+v]=int(ref==answers[v]==gold)
    return out


def decode(records,rows,views=VIEWS):
    expected=[(i,o,v) for i in range(len(records)) for o in "HV" for v in views]
    require([(int(q["id"]),q["order"],q["view"]) for q in rows]==expected,"Missing, reordered or duplicate rows")
    groups=defaultdict(dict)
    for q in rows:
        groups[int(q["id"]),q["order"]][q["view"]]=q["raw"]
    return [{o:score(r,groups[i,o]) for o in "HV"} for i,r in enumerate(records)]


def boot(strata,seed=9612):
    rng=random.Random(seed)
    n=sum(map(len,strata))
    require(n>0 and all(strata),"Empty stratum")
    values=sorted(100*sum(sum(rng.choices(g,k=len(g))) for g in strata)/n for _ in range(5000))
    return [round(x,2) or 0.0 for x in (100*sum(map(sum,strata))/n,values[125],values[4874])]


def interval(x):
    return f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"


def stats():
    rec=panels()["confirm"]
    table={k:decode(rec,verified(ROOT,k,source(k))) for k in KEYS}
    out=[]
    for key,items in table.items():
        for i,pair in enumerate(items):
            for order,row in pair.items():
                out.append(dict(model=key,id=i,pos=rec[i]["places"][0],order=order,**row))
    results=[]
    for arm in LABELS:
        keys=[k for k in table if k.split("-")[0]==arm]
        for goals in ((2,6),(0,8),(0,),(2,),(6,),(8,)):
            ids=[i for i,r in enumerate(rec) if r["places"][0] in goals]
            diff=lambda k,i:table[k][i]["H"]["row"]-table[k][i]["V"]["row"]
            strata=[[mean(diff(k,i) for k in keys) for i in ids if rec[i]["places"][0]==pos] for pos in goals]
            part={o:[table[k][i][o] for k in keys for i in ids] for o in "HV"}
            rates={o:{m:100*mean(x[m] for x in rows) for m in rows[0]} for o,rows in part.items()}
            results.append(dict(arm=arm,goals=list(goals),n=len(ids),rates=rates,contrast=boot(strata),
                per_seed=[100*mean(diff(k,i) for i in ids) for k in keys]))
    return results,out


def build():
    results,rows=stats()
    p=next(x for x in results if x["arm"]=="dual" and x["goals"]==[2,6])
    def fmt(x,m):
        return " / ".join(f"{x['rates'][o][m]:.1f}" for o in "HV")
    lines=["# Phase 9.6　替换一个格子，答案跟着谁走？","",
        f"预先指定右上、左下两个终点。双序模型跟随同行错误角的比例，先水平 / 先垂直为 **{fmt(p,'row')}%**。水平减垂直为 **{interval(p['contrast'])}** 个百分点（95% 区间）。",
        "按种子 913、916、917 的差值为 "+"、".join(f"{v:+.1f}" for v in p["per_seed"])+" 个百分点。",
        "区间下界高于零，支持这两个终点的顺序差异。" if p["contrast"][1]>0 else "结果未确认预期的正向顺序差异。",
        "","80 张新底图，每个终点 20 张，九个数字互异。分别用第十个数字替换一个角，其他格子不变。每条指令独立贪心生成，七组权重共 5,600 条回答。跟随要求原图命中该位置旧数字，替换后又回答新数字。分母包含所有底图。未根据原图正确性筛选。","",
        "表 1　每格为先水平 / 先垂直，单位 %。保持正确要求替换同行错误角前后均答对。","",
        "|模型|终点|原图正确|跟随目标|跟随同行错误角|跟随同列错误角|跟随对角|换同行角改答|保持正确|","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in results:
        name="、".join({0:"左上",2:"右上",6:"左下",8:"右下"}[j] for j in x["goals"])
        lines.append("|"+LABELS[x["arm"]]+"|"+name+"|"+"|".join(fmt(x,m) for m in
                   ("hit","target","row","column","opposite","change_row","retain_row"))+"|")
    case=26
    grid=panels()["confirm"][case]
    answers={(q["order"],q["view"]):q["raw"] for q in verified(ROOT,"dual-913",source("dual-913")) if int(q["id"])==case}
    require(grid["places"][:2]==[2,0],"Example endpoint")
    lines+=["","在底图内配对两种指令，先平均三个训练种子，再按终点分层抽取整张底图，重采样 5,000 次。区间不含重新训练的不确定性。基座仅评测一次。其余终点为描述性结果。观察到的是输出对局部替换的依赖，不能推断内部注意力或一般空间推理能力。","",
         "## 同一张图的两个回答","",
         f"事后选取双序模型种子 913 的底图 {case} 作为示例。三行数字依次为 "+ " / ".join(grid["grid"][j:j+3] for j in (0,3,6))+"。两种顺序都应读右上角。每次替换均从原图开始。","",
         "表 2　替换左上角时，正确答案保持不变。","",
         "|输入|正确答案|右→上|上→右|","|---|---:|---:|---:|"]
    for view,name in zip(VIEWS,("原图","换右上","换左上","换右下","换左下"),strict=True):
        label=name if view=="original" else name+"为 "+grid["new"]
        gold=grid["new"] if view=="target" else grid["grid"][2]
        lines.append(f"|{label}|{gold}|{answers['H',view]}|{answers['V',view]}|")
    lines+=["",
         "[按底图计分](effects.csv) · [逐模型统计](summary.json) · [预设协议](protocol.json) · [示例原始回答](dual-913.csv)"]
    return {"effects.csv":csv_text(rows),"summary.json":json.dumps(results,indent=2),"report.md":"\n".join(lines)+"\n"}


def publish(folder,files):
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    for f,content in files.items():
        path=folder/f
        if check:
            require(path.read_bytes()==content.encode("utf8"),f)
        else:
            path.write_bytes(content.encode("utf8"))
    print(folder.name,"verified",("("+str(len(files))+" files)") if check else files["report.md"].splitlines()[2])


if __name__=="__main__":
    publish(ROOT,build())
