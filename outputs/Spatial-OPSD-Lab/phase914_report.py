"""Check every image and crop hash, then estimate within-board effects."""
import json
from statistics import mean
from phase914_design import (ROOT,KEYS,SPEC,plan,normalize,digit,layouts,prior_glyphs,read,require,question,direct)
from phase911_report import ARMS,NAMES
from phase910_report import paired
from phase96_report import verified,publish,csv_text,interval


def panel():
    require(read(ROOT/"protocol.json")==plan(),"9.14 protocol")
    m=read(ROOT/"manifest.json")
    gs=m["glyphs"]
    require(len(set(gs))==len(gs)==SPEC["n"]*26 and not prior_glyphs().intersection(gs),"Glyph leakage")
    boards=m["boards"]
    require(len(boards)==len({tuple(r["moves"]) for r in boards})==SPEC["n"],"Duplicate routes")
    tiles=set()
    for r,b in zip(boards,layouts(),strict=True):
        require({k:r[k] for k in b}==b and r["target"]!=12,"Board mismatch")
        a,c=r["crops"]
        require(len(a)==len(c)==25 and [i for i in range(25) if a[i]!=c[i]]==[r["target"]],"Crop mismatch")
        require(r["new"] not in r["digits"] and r["digits"].count(r["digits"][r["target"]])==1,"Digit ambiguity")
        tiles.update(a+c)
    require(len(tiles)==len(gs) and len({h for r in boards for h in r["images"]})==len(boards)*2,"Repeated images")
    return boards


def score(k,rows,boards):
    data={r["id"]:r for r in rows}
    require(len(data)==len(rows),"Duplicate outputs")
    def take(name,limit,image=""):
        r=data.pop(name)
        n=int(r["tokens"])
        require(0<=n<=limit and r["ended"]==str(int(n<limit)) and r["image"]==image,name)
        return r["raw"],n<limit
    detail=[]
    for i,b in enumerate(boards):
        text,ended=take(f"plan-{i}",SPEC["planner_tokens"])
        pos=normalize(text,ended)
        gold=[b["digits"][b["target"]],b["new"]]
        info=dict(model=k,id=i,length=len(b["moves"]),moves=" ".join(b["moves"]),target=b["target"],
                  predicted="" if pos is None else pos,valid=int(pos is not None),plan_ok=int(pos==b["target"]),
                  gold=gold[0],new=gold[1],planner_prompt=question(b["moves"]),direct_prompt=direct(b["moves"]))
        for method in ("direct","planned","opposite"):
            guesses=[]
            strict=[]
            for j in range(2):
                name=f"{method}-{i}-{j}"
                if method=="direct":
                    answer,done=take(name,SPEC["direct_tokens"],b["images"][j])
                    strict.append(answer if done else "")
                elif pos is not None:
                    z=pos if method=="planned" else 24-pos
                    answer,done=take(name,SPEC["ocr_tokens"],b["crops"][j][z])
                else:
                    answer,done="",False
                guess=digit(answer,done)
                guesses.append(guess)
                info[f"{method}_{j}"]=guess if guess is not None else ""
            info[method]=int(guesses==gold)
            info[method+"_single"]=mean(int(x==y) for x,y in zip(guesses,gold,strict=True))
            if method=="direct":
                info["strict"]=int(strict==gold)
                info["format"]=int(None not in guesses)
        require(not info["planned"] or info["plan_ok"],"Wrong crop passed")
        require(not info["opposite"] or pos==24-b["target"],"Wrong control passed")
        detail.append(info)
    require(not data,"Unexpected outputs")
    return detail


def analyze():
    boards=panel()
    weights=plan()["weights"]
    data={k:score(k,verified(ROOT,k,weights[k]),boards) for k in KEYS}
    def rates(keys,l=None):
        rows=[r for k in keys for r in data[k] if l is None or r["length"]==l]
        return {m:100*mean(r[m] for r in rows) for m in
                ("valid","plan_ok","strict","format","direct","planned","opposite","direct_single","planned_single")}
    paired_effect={}
    for a,keys in ARMS.items():
        delta=[[mean(data[k][i]["planned"]-data[k][i]["direct"] for k in keys)] for i in range(len(boards))]
        paired_effect[a]=paired(delta,SPEC["bootstrap_seed"],SPEC["replicates"])
    versus_base={}
    for m in ("plan_ok","direct","planned"):
        delta=[[mean(data[k][i][m]-data["base"][i][m] for k in KEYS[1:])] for i in range(len(boards))]
        versus_base[m]=paired(delta,SPEC["bootstrap_seed"],SPEC["replicates"])
    errors={}
    for k,items in data.items():
        errors[k]=dict(invalid=sum(1-r["valid"] for r in items),
                       wrong_pos=sum(r["valid"]-r["plan_ok"] for r in items),
                       read_error=sum(r["plan_ok"]-r["planned"] for r in items),
                       passed=sum(r["planned"] for r in items))
    allrows=sum(data.values(),[])
    return dict(arms={a:rates(keys) for a,keys in ARMS.items()},per_model={k:rates([k]) for k in KEYS},
                lengths={a:{str(l):rates(keys,l) for l in SPEC["steps"]} for a,keys in ARMS.items()},
                paired=paired_effect,versus_base=versus_base,errors=errors,calls=sum(3+4*r["valid"] for r in allrows),
                peak=max(read(ROOT/f"{k}.json")["peak"] for k in KEYS)),allrows


def markdown(x):
    s=x["arms"]["correction"]
    lines=["# Phase 9.14　用新路径检验规划和裁图","",
        f"**预设比较**　32 组新图中，纠错组三种子的平均两图正确率，直接看整图为 {s['direct']:.2f}%，按模型行列裁图后为 {s['planned']:.2f}%。工具流程减直接作答为 {interval(x['paired']['correction'])} 个百分点（配对 95% 区间）。","",
        "## 这次改变了什么","",
        "在生成新样本前固定 9.13 的末行坐标解析规则。每组独用一条五步或六步指令，起点均在 5×5 中心。两种长度各 16 条。原图与替换图只改正确终点的数字。目标数字仅出现一次，替换数字在原图不存在。","",
        "1. 直接作答时，看整图和移动指令，最多 512 个 token。按完整末行的单个数字计分，另保留整段只含数字的严格得分。","2. 工具流程先只看文字，给出尺寸和起点行列，最多 512 个 token。程序按生成的行列截取对应格并放大到 168×168，再由相同模型读数，上限 6 个 token。无效规划计错。","3. 对照流程将模型预测位置绕中心旋转 180° 后裁图。规划错时，这个位置可能恰好命中目标。程序没有读取正确数字来决定裁图。","",
        "表 1　每种条件按组计分，单位 %。两张图都正确才计成功。坐标列检查文字规划，整图格式列检查两次回答是否都能解析。","",
        "|配置|坐标可解析|坐标正确|整图格式|整图严格|整图末行|预测位置裁图|旋转位置裁图|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in [*x["per_model"].items(),("纠错均值",s)]:
        lines.append("|"+name+"|"+"|".join(f"{r[m]:.2f}" for m in
                    ("valid","plan_ok","format","strict","direct","planned","opposite"))+"|")
    lines+=["","表 2　两种长度分别计分。单图列按两张图片各自的正确性取均值，单位 %。","",
            "|配置|步数|整图单张|整图两张|裁图单张|裁图两张|","|---|---:|---:|---:|---:|---:|"]
    for a in ("base","correction"):
        for length,r in x["lengths"][a].items():
            lines.append(f"|{NAMES[a]}|{length}|"+"|".join(f"{r[m]:.2f}" for m in
                      ("direct_single","direct","planned_single","planned"))+"|")
    lines+=["","表 3　按最先失败的步骤拆分，每行共 32 组。读数失败指坐标正确，至少一张图上的读数错误或无效。","",
            "|配置|坐标无效|坐标错误|读数失败|两图成功|","|---|---:|---:|---:|---:|"]
    for k,e in x["errors"].items():
        lines.append(f"|{k}|{e['invalid']}|{e['wrong_pos']}|{e['read_error']}|{e['passed']}|")
    effects=x["versus_base"]
    lines+=["","## 解释边界","",
        f"固定推理流程后，纠错组减基座的两图正确率差值为整图 {interval(effects['direct'])}、工具辅助 {interval(effects['planned'])} 个百分点。文字坐标正确率差值为 {interval(effects['plan_ok'])} 个百分点。这些比较属于探索性分析。若所有图组差值均为零，区间退化不能证明等效。","",
        f"基座使用同一工具流程后的差值为 {interval(x['paired']['base'])} 个百分点。工具收益不能作为训练收益。两种流程的信息量、调用次数、输入图像和输出预算均有差异。真实照片还缺少这种已知网格边界。","",
        f"本轮新增 {x['calls']:,} 次生成，峰值分配显存 {x['peak']:.2f} GiB。832 个新字形来自 MNIST 训练分区，按像素哈希与前序 13,480 个字形互斥，评测不更新参数。按底图平均三种子的差异，配对重采样 5,000 次。样本数有限，区间仅描述本设计的图组差异。","",
        "[协议](protocol.json) · [逐组计分和提示](per_group.csv) · [完整统计](summary.json) · [基座原始回答](base.csv)"]
    return "\n".join(lines)+"\n"


def build():
    x,details=analyze()
    return {"summary.json":json.dumps(x,indent=2),"report.md":markdown(x),"per_group.csv":csv_text(details)}


if __name__=="__main__":
    publish(ROOT,build())
