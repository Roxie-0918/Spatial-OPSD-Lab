"""Audit compact output format, coordinate matching, answer correctness and training masks."""
import math
import re
import json
import random
from pathlib import Path
from phase915_report import DEV,boards_for,interval
from phase915_design import sha,read,require,inner
from phase916_design import ROOT as OLD
from phase96_report import publish,csv_text
ROOT=OLD.parent/"phase920-dev"


def analyze():
    p=read(ROOT/"protocol.json")
    require(p["code"]==sha(Path(__file__).with_name("phase920_run.py")) and p["dev"]==sha(DEV/"manifest.json")
            and p["previous"]==sha(OLD/"protocol.json") and p["source"]==sha(OLD/"teacher.json")
            and p["selection"]==sha(OLD/"selection.json"),"Protocol")
    for f,h in read(ROOT/"checks.json").items():
        if not f.endswith(".safetensors") or (ROOT/f).exists():
            require(sha(ROOT/f)==h,f)
    boards=boards_for(DEV)
    data={}
    summary={}
    for k in ["base"]+p["arms"]:
        stats={}
        if k!="base":
            steps=read(ROOT/(k+"-steps.json"))
            rng=random.Random(913)
            order=[]
            for _ in range(2):
                o=list(range(60))
                rng.shuffle(o)
                order+=o
            require(order==[r["batch"] for r in steps],k)
            for r in steps:
                loss=sum(ce+kl*(k=="teacher" or (k=="greedy" and match))
                         for ce,kl,match in zip(r["ce"],r["kl"],r["match"],strict=True))/4
                require(math.isclose(loss,r["loss"],rel_tol=1e-5),k)
            stats["matched"]=sum(sum(r["match"]) for r in steps)
        raw=read(ROOT/(k+".json"))
        records={r["id"]:r for r in raw}
        require(len(records)==len(raw)==144,k)
        rows=[]
        for i,b in enumerate(boards):
            pos=[]
            digits=[]
            exact=[]
            for v in range(3):
                r=records[f"{i}-{v}"]
                require(r["image"]==b["images"][v] and 0<=r["tokens"]<=8 and r["ended"]==int(r["tokens"]<8),k)
                m=re.match(r"([1-5]),([1-5]),([0-9])",r["raw"])
                pos.append((int(m[1])-1)*5+int(m[2])-1 if m else None)
                digits.append(m[3] if m else "")
                exact.append(bool(m and r["ended"] and len(r["raw"])==5))
            j=b["target"]
            gold=b["digits"][j]
            hit=int(digits[:2]==[gold,b["new"]])
            rows.append(dict(model=k,id=i,length=len(b["moves"]),inner=int(inner(j)),
                format=int(None not in pos[:2]),location=int(pos[:2]==[j,j]),both=hit,
                exact=int(hit and all(exact[:2])),joint=int(hit and pos[:2]==[j,j]),
                robust=int(hit and digits[2]==gold)))
        for f in ("format","location","both","exact","joint","robust"):
            stats[f]=sum(r[f] for r in rows)
        data[k]=rows
        summary[k]=stats
    for k in ("teacher","greedy"):
        summary[k]["delta"]=interval([[dict(r,ref=b["both"])] for r,b in zip(data[k],data["coordinate"])],"both","ref")
    return summary,sum(data.values(),[])


if __name__=="__main__":
    s,rows=analyze()
    lines=["# Phase 9.20　整图学生自行输出行、列、数字","","单种子 913，复用开发图。训练以冻结文字规划的预测前缀做交叉熵，coordinate 仅学习前缀，teacher 在此前缀后加裁图教师 KL，greedy 只在四个前缀 token 均是学生逐位置贪心选择时加 KL。没有真值数字监督。","",
          "表 1　一次生成，前五个字符解析，严格数字列另要求恰好五个字符并正常结束。除前缀匹配外均为 48 组中的成功数。","",
          "|配置|训练前缀匹配 /480|两图格式|两图坐标|两图数字|严格数字|坐标数字均对|三图数字|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in s.items():
        lines.append("|"+k+"|"+"|".join(str(r.get(f,"—")) for f in ("matched","format","location","both","exact","joint","robust"))+"|")
    lines+=["","测试无外部坐标、裁图或二次调用。提示显式给出网格尺寸及起点。未监督 EOS，格式与定位分别检查。greedy 为匹配筛选，不能当作完整轨迹在线蒸馏。",""]
    publish(ROOT,{"report.md":"\n".join(lines),"summary.json":json.dumps(s,indent=2),"per_group.csv":csv_text(rows)})
