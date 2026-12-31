"""Recompute prompt-channel comparisons from first-token predictions."""
import json
from phase924_design import ROOT,SOURCE,MODELS,MODES,spec,sha,read,require,endpoint
from phase99_audit import TRAIN,ROOT as GATE,train_labels
from phase915_report import interval,inner
from phase96_report import publish,csv_text


def analyze():
    require(read(ROOT/"protocol.json")==spec(),"Source")
    boards=read(SOURCE/"manifest.json")["boards"]
    require(len(boards)==64,"Boards")
    post=read(GATE/"posthoc.json")
    ids=train_labels(read(TRAIN/"split.json")["train"],post)
    code={r["gold"]:ids[r["id"]] for r in post["labels"]}
    stats={}
    rows=[]
    for mode in MODES:
        path=ROOT/(mode+".json")
        require(sha(path)==read(ROOT/"checks.json")[mode],"Scores")
        outputs=read(path)
        require(set(outputs)==set(MODELS),mode)
        for model,preds in outputs.items():
            require(len(preds)==192,model)
            rr=[]
            for i,b in enumerate(boards):
                z=b["target"]
                require(z==endpoint(7,b["path"]),"Position")
                a,y,c=preds[3*i:3*i+3]
                gold=code[b["digits"][z]]
                hit=int((a,y)==(gold,code[b["new"]]))
                rr.append(dict(model=model,mode=mode,id=i,length=len(b["path"]),
                    inner=int(inner(endpoint(5,b["path"]))),both=hit,robust=int(hit and c==gold),
                    formatted=int(a in code.values() and y in code.values()),target_change=int(a!=y),
                    other_change=int(a!=c)))
            rows.extend(rr)
            stats[model+"-"+mode]={k:sum(r[k] for r in rr) for k in
                  ("both","robust","formatted","target_change","other_change")}
    effects={}
    for model in MODELS:
        for a,b in [("route_user","original"),("user","route_user"),("sentence","compact"),("original","compact")]:
            x,y=[[t for t in rows if t["model"]==model and t["mode"]==m] for m in (a,b)]
            effects[model+"-"+a+"-"+b]=interval([[dict(t,ref=r["both"])] for t,r in zip(x,y,strict=True)],"both","ref",92401)
    return dict(stats=stats,effects=effects),rows


if __name__=="__main__":
    s,rows=analyze()
    lines=["# Phase 9.24　相同真坐标放在不同位置时，模型能否读对数字？","",
           "复用 9.21 的 64 张 5×5 底图及单格干预。所有分支都给程序真坐标，只检查紧接着的首个 token。","",
           "表 1　原图与目标替换图都正确的组数，分母 64。","","|模型|行列查询|路径加行列查询|路径加紧凑前缀|路径加自然语言前缀|9.23 原提示加真前缀|","|---|---:|---:|---:|---:|---:|"]
    for k in MODELS:
        lines.append("|"+k+"|"+"|".join(str(s["stats"][k+"-"+m]["both"]) for m in MODES)+"|")
    lines+=["","表 2　按图配对差值与 95% 区间，单位为百分点。主比较为基座首列差值。","",
            "|模型|路径加行列查询减原提示真前缀|自然语言前缀减紧凑前缀|","|---|---:|---:|"]
    for k in MODELS:
        lines.append("|"+k+"|"+"|".join(f"{d:+.2f} [{l:+.2f}, {h:+.2f}]" for d,l,h in
              (s["effects"][k+"-route_user-original"],s["effects"][k+"-sentence-compact"]))+"|")
    lines+=["","表 3　两张图均输出数字首 token 的组数，分母 64。","","|模型|行列查询|路径加行列查询|路径加紧凑前缀|路径加自然语言前缀|原提示真前缀|","|---|---:|---:|---:|---:|---:|"]
    for k in MODELS:
        lines.append("|"+k+"|"+"|".join(str(s["stats"][k+"-"+m]["formatted"]) for m in MODES)+"|")
    lines+=["","路径加行列查询未得到两图均以数字开头的组，零分不能当作视觉读错。参见[事后延长生成](long/summary.json)。主比较同时改变提示、角色、答案格式。自然语言与紧凑前缀两组共享同一用户问题，但表达和长度不同。不能据此宣称坐标规划能力提高。","",
            "[全部计数与差值](summary.json) · [逐组记录](per_group.csv) · [提示生成](../../phase924_design.py)",""]
    publish(ROOT,{"report.md":"\n".join(lines),"summary.json":json.dumps(s,indent=2),"per_group.csv":csv_text(rows)})
