"""Replay actual-prefix logs and separate free generation from forced locations."""
import json
import math
import random
import re
from pathlib import Path
from collections import Counter
from phase915_design import DEV,sha,read,require,inner
from phase915_report import boards_for,interval
from phase916_design import ROOT as TRAIN
from phase916_design import endpoint
from phase96_report import csv_text,publish
from phase99_audit import TRAIN as ORIGINAL, ROOT as GATE, train_labels
ROOT=TRAIN.parent/"phase923-prefix"
WARM=TRAIN.parent/"phase920-dev"


def analyze():
    protocol=read(ROOT/"protocol.json")
    require(protocol["code"]==sha(Path(__file__).with_name("phase923_run.py")) and
            protocol["selection"]==sha(TRAIN/"selection.json") and protocol["dev"]==sha(DEV/"manifest.json")
            and protocol["train"]==sha(TRAIN/"train.json") and protocol["prior"]==sha(WARM/"protocol.json")
            and protocol["warm"]==read(WARM/"checks.json")["coordinate.safetensors"],"Source")
    for f,h in read(ROOT/"checks.json").items():
        require(sha(ROOT/f)==h,f)
    boards=boards_for(DEV)
    token_map={tuple(t):z for z,t in enumerate(read(ROOT/"tokens.json"))}
    require(len(token_map)==25,"Token map")
    post=read(GATE/"posthoc.json")
    by_id=train_labels(read(ORIGINAL/"split.json")["train"],post)
    code={by_id[t["id"]]:t["gold"] for t in post["labels"]}
    sel=read(TRAIN/"selection.json")
    targets=[endpoint(5,b["moves"]) for b in read(TRAIN/"train.json")["boards"]]
    order=list(range(60))
    random.Random(913).shuffle(order)
    stats={}
    panels={}
    initials=set()
    for arm in ["warm"]+protocol["arms"]:
        summary={}
        if arm!="warm":
            log=read(ROOT/(arm+"-steps.json"))
            initials.add(log["initial"])
            adapter=ROOT/(arm+".safetensors")
            if adapter.exists():
                require(sha(adapter)==log["adapter"],arm)
            require(log["drift"]<=1e-6 and [r["batch"] for r in log["steps"]]==order,arm)
            valid=match=student_hit=teacher_hit=0
            for r in log["steps"]:
                j=r["batch"]
                require(r["teacher"]==[sel["positions"][i] for i in sel["selected"][2*j:2*j+2] for _ in (0,1)],arm)
                require([token_map.get(tuple(t)) for t in r["generated"]]==r["student"],"Student prefix")
                require(all(len(r[f])==4 for f in ("ce","kl","teacher","student")) and r["norm"]>0 and
                        all(math.isfinite(x) and x>=-1e-5 for x in r["ce"]+r["kl"]),"Training log")
                valid+=sum(x is not None for x in r["student"])
                expected=[targets[i] for i in sel["selected"][2*j:2*j+2] for v in range(2)]
                student_hit+=sum(x==y for x,y in zip(r["student"],expected))
                teacher_hit+=sum(x==y for x,y in zip(r["teacher"],expected))
                match+=sum(x==y for x,y in zip(r["student"],r["teacher"]))
            summary.update(valid=valid,match=match,student_hit=student_hit,teacher_hit=teacher_hit,
                           kl_examples=valid if arm!="coordinate" else 0,peak=log["peak"])
        out=read(ROOT/(arm+".json"))
        require(len(out["raw"])==len(out["forced"])==144,arm)
        if arm=="warm":
            summary["previous_raw_changes"]=sum(a["raw"]!=b["raw"] for a,b in
                zip(out["raw"],read(WARM/"coordinate.json"),strict=True))
        rows=[]
        guesses=[]
        for i,b in enumerate(boards):
            loc=[]
            digits=[]
            strict=[]
            forced=[]
            for v in range(3):
                r=out["raw"][3*i+v]
                require(r["id"]==f"{i}-{v}" and r["image"]==b["images"][v] and
                        0<=r["tokens"]<=8 and r["ended"]==int(r["tokens"]<8),arm)
                m=re.match(r"([1-5]),([1-5]),([0-9])",r["raw"])
                loc.append((int(m[1])-1)*5+int(m[2])-1 if m else None)
                digits.append(m[3] if m else "")
                strict.append(bool(m and r["ended"] and len(r["raw"])==5))
                forced.append(code.get(out["forced"][3*i+v],""))
            guesses+=loc[:2]
            j=b["target"]
            gold=b["digits"][j]
            hit=digits[:2]==[gold,b["new"]]
            correct=loc[:2]==[j,j]
            oracle=forced[:2]==[gold,b["new"]]
            rows.append(dict(model=arm,id=i,length=len(b["moves"]),inner=int(inner(j)),target=j,
                loc0=loc[0],loc1=loc[1],digit0=digits[0],digit1=digits[1],format=int(None not in loc[:2]),
                location=int(correct),both=int(hit),joint=int(correct and hit),exact=int(hit and all(strict[:2])),
                robust=int(hit and digits[2]==gold),forced=int(oracle),forced_all=int(oracle and forced[2]==gold),
                moved=int(loc[0]!=loc[1]),unrelated=int(loc[0]!=loc[2])))
        summary.update({k:sum(t[k] for t in rows) for k in ("format","location","both","joint","exact","robust","forced","forced_all","moved","unrelated")})
        summary["most_common"]=Counter(guesses).most_common(3)
        panels[arm]=rows
        stats[arm]=summary
    require(len(initials)==1,"Initials")
    comparisons={}
    for a,b in [("aligned","fixed"),("fixed","coordinate"),("aligned","coordinate")]:
        contrasts={}
        for field in ("joint","both","location","forced"):
            contrasts[field]=interval([[dict(t,ref=r[field])] for t,r in zip(panels[a],panels[b],strict=True)],field,"ref",92301)
        comparisons[a+"-"+b]=contrasts
    return dict(arms=stats,effects=comparisons),sum(panels.values(),[])


if __name__=="__main__":
    s,rows=analyze()
    lines=["# Phase 9.23　学生实际生成的坐标能否帮助读数蒸馏？","",
        "从 9.20 的 coordinate-913 继续训练一轮。warm 为起点。coordinate 仅继续学习冻结文字规划的坐标伪标签，fixed 和 aligned 额外在当前学生生成的四个 token 后蒸馏首数字。fixed 裁教师预测格，aligned 裁学生生成格。格式无效时读数损失为零，坐标监督保留。","",
        "表 1　训练共 240 张图。匹配指学生与冻结规划的坐标一致。测试共 48 组，原图和单格替换图均成功才计分。","",
        "|组别|前缀有效|匹配|施加 KL|两图格式|坐标对|数字对|严格数字|坐标数字都对|强制真坐标后数字对|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in s["arms"].items():
        lines.append("|"+k+"|"+"|".join(str(r.get(f,"—")) for f in ("valid","match","kl_examples","format","location","both","exact","joint","forced"))+"|")
    lines+=["","事后按指令计算终点。训练时固定教师的坐标正确 "+str(s["arms"]["fixed"]["teacher_hit"])+"/240，按学生位置裁图的 aligned 分支裁中目标 "+str(s["arms"]["aligned"]["student_hit"])+"/240。匹配教师与命中目标是两个指标。",
            "","表 2　按底图和步数、内外圈分层配对的差值与 95% 区间，单位为百分点。","",
            "|比较|坐标数字都对|数字对|强制真坐标后数字对|","|---|---:|---:|---:|"]
    for k,r in s["effects"].items():
        lines.append("|"+k+"|"+"|".join(f"{d:+.2f} [{l:+.2f}, {h:+.2f}]" for d,l,h in (r["joint"],r["both"],r["forced"]))+"|")
    lines+=["","除强制前缀外，推理为整图加指令，单次贪心生成，不调用工具。解析开头五个字符，严格数字另要求恰好五个字符和 EOS。强制真前缀只检查下一 token，属于特权诊断。仅在生成坐标后的读数位置做反向 KL，坐标部分采用交叉熵。","",
            "单种子、复用 9.15 开发图。若学生与教师选格不同，fixed 的答案可能和前缀不一致，aligned 也可能读对错误格。零宽区间不能证明等效。","",
            "[逐图记录](per_group.csv) · [统计](summary.json) · [协议](protocol.json)",""]
    publish(ROOT,{"report.md":"\n".join(lines),"summary.json":json.dumps(s,indent=2),"per_group.csv":csv_text(rows)})
