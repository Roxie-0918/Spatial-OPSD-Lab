"""Offline accounting for path planning, strict tool execution and OCR controls."""
import json
from statistics import mean
from phase912_design import ROOT,KEYS,VIEWS,parse,paths,plan,endpoint,require,read,SPEC
from phase911_report import panel,predictions,ARMS,LABEL,measure,VIEWS as EDITS
from phase96_report import verified,publish,csv_text,interval
from phase910_report import paired

METHODS={"route":"完整 5×5，读指令","both":"完整图，补大小及起点",
         "center":"中心 3×3，读原指令","coordinate":"完整图，给终点行列",
         "planned":"模型算行列，再裁一格","oracle":"程序算行列，再裁一格"}
KINDS={"short":"两步内圈","side":"三步边格","detour":"四步绕行","outer":"四步外角"}


def decode(rows,output):
    prompts=list(paths())
    expected=[k for k,_ in prompts]+[f"{name}-{i}-{v}" for name in ("center","planned","oracle")
                                      for i in range(len(rows)) for v in VIEWS]
    require([r["id"] for r in output]==expected,"Mixed output order")
    raw={r["id"]:r["raw"] for r in output}
    digest={r["id"]:r["image"] for r in output}
    require(all(not digest[k] and isinstance(raw[k],str) for k,_ in prompts),"Text planner")
    plans=[]
    for key,moves in prompts:
        pos=endpoint(5,moves)
        decoded=parse(raw[key])
        plans.append(dict(task=key.split("-")[0],path=" ".join(moves),raw=raw[key],
                          gold=f"{pos//5+1},{pos%5+1}",valid=int(decoded is not None),ok=int(decoded==pos)))
    duplicates=0
    disagreements=0
    for i,r in enumerate(rows):
        name=f"short-{i//10}"
        require(dict(prompts)[name]==r["moves"],"Planner direction")
        idx=parse(raw[name])
        for v in VIEWS:
            suffix=f"-{i}-{v}"
            tool,oracle,center=[k+suffix for k in ("planned","oracle","center")]
            require(len(digest[oracle])==len(digest[center])==64,"Missing reference images")
            if idx is None:
                require(not raw[tool] and not digest[tool],"Malformed plan executed")
            else:
                require(len(digest[tool])==64 and (idx==r["target"])==(digest[tool]==digest[oracle]),"Crop mismatch")
                if idx==r["target"]:
                    duplicates+=1
                    disagreements+=int(raw[tool]!=raw[oracle])
        for k in ("planned","oracle","center"):
            require((digest[k+f"-{i}-original"]!=digest[k+f"-{i}-target"])==
                    (k!="planned" or idx==r["target"]),"Bad intervention")
    return raw,plans,duplicates,disagreements


def analyze():
    protocol=plan()
    require(read(ROOT/"protocol.json")==protocol,"9.12 protocol")
    rows=panel()
    prev=predictions(rows)
    visits=[]
    methods={}
    planners=[]
    duplicates=disagreements=0
    images={}
    for k in KEYS:
        data=verified(ROOT,k,protocol["weights"][k])
        for x in data:
            if x["id"].startswith(("center-","oracle-")):
                require(images.setdefault(x["id"],x["image"])==x["image"],"Cross-model crop")
        answers,checks,n,diff=decode(rows,data)
        duplicates+=n
        disagreements+=diff
        planners.extend(dict(model=k,**x) for x in checks)
        for i,r in enumerate(rows):
            action=answers[f"short-{i//10}"]
            for name in METHODS:
                out=[prev[k,i,name][v] if name in ("route","coordinate","both") else answers[f"{name}-{i}-{v}"]
                     for v in VIEWS]
                gold=[r["digits"][r["target"]],r["new"]]
                hits=[int(x==y) for x,y in zip(out,gold,strict=True)]
                route_ok=parse(action)==r["target"]
                pair=int(all(hits))
                if name=="planned":
                    require(not pair or route_ok,"Wrong tool succeeded on both images")
                methods[k,i,name]=dict(pair=pair,single=mean(hits))
                visits.append(dict(model=k,id=i,path=" ".join(r["moves"]),method=name,model_plan=action,
                              plan_ok=int(route_ok),gold=gold[0],new=gold[1],original=out[0],edited=out[1],pair=pair))
    def rates(keys):
        return {m:{field:100*mean(methods[k,i,m][field] for k in keys for i in range(len(rows)))
                   for field in ("pair","single")} for m in METHODS}
    comparisons={}
    for m,b in [("center","route"),("oracle","coordinate"),("planned","oracle")]:
        diffs=[[mean(methods[k,i,m]["pair"]-methods[k,i,b]["pair"] for k in KEYS[1:])] for i in range(len(rows))]
        comparisons[m+"-"+b]=paired(diffs,SPEC["bootstrap_seed"],SPEC["replicates"])
    scores={k:{kind:sum(r["ok"] for r in planners if r["model"]==k and r["task"]==kind)
               for kind in KINDS} for k in KEYS}
    valid=sum(r["valid"] for r in planners)
    calls=sum(32+2*len(rows)*len(VIEWS)+20*sum(r["valid"] for r in planners if r["model"]==k and
              r["task"]=="short") for k in KEYS)
    return dict(arms={a:rates(keys) for a,keys in ARMS.items()},per_model={k:rates([k]) for k in KEYS},
                scores=scores,paired=comparisons,equal_crops=duplicates,disagreements=disagreements,
                syntax_valid=valid,calls=calls),visits,planners


def markdown(x):
    r=x["arms"]["correction"]
    lines=["# Phase 9.12　把方向规划和看图读数分开","",
           f"**同一批 80 组图**　纠错组完整图两次都对的比例为 {r['route']['pair']:.2f}%，只保留中心九格后为 {r['center']['pair']:.2f}%，差值 {interval(x['paired']['center-route'])} 个百分点。后者改变了测试输入，没有更新权重。","",
           "表 1　每组的两张图只在正确内格上不同。单张按 160 次作答统计，两图都对按 80 组统计，单位 %。","",
           "|条件|基座单张|基座两图|纠错单张|纠错两图|","|---|---:|---:|---:|---:|"]
    for m,name in METHODS.items():
        lines.append("|"+name+"|"+"|".join(f"{x['arms'][a][m][metric]:.2f}" for a in ("base","correction")
                                           for metric in ("single","pair"))+"|")
    lines+=["","- **中心九格**只去掉外圈，原指令和单格像素尺寸不变。所有两步题都落在中心九格内。它同时改变了画幅、网格尺寸和终点相对边界的位置，不能单独识别哪一个因素起作用。","- **给终点行列**仍然需要模型在完整图中找到目标。**程序裁一格**直接用已知网格几何和指令算出目标，再把那一格放大到 168×168。两者都提供特权信息。","- **模型算行列**先让同一模型只看文字输出行列，程序解析结果并按该位置裁图，再用同一模型读数字。无效坐标不重试、不兜底，两图均记错。程序知道网格边界。该流程额外调用了模型和工具，不能算作原模型端到端能力。","",
            "表 2　文字规划答对的指令数，每列 8 条。只有第一列接入裁图，其余检查更长路径。","",
            "|模型|两步内圈|三步边格|四步绕行|四步外角|","|---|---:|---:|---:|---:|"]
    for k,d in x["scores"].items():
        lines.append("|"+k+"|"+"|".join(str(d[t]) for t in KINDS)+"|")
    lines+=["",f"每个模型只运行 32 条文字指令，四个模型中有 {x['syntax_valid']}/128 条符合行、列各为 1–5 的逗号分隔格式。同一指令的坐标复用到十组图。两个裁图条件中有 {x['equal_crops']} 次得到相同像素，其中 {x['disagreements']} 次输出不同。","",
        "## 适用范围","",
        f"本轮共 {x['calls']:,} 次新增生成，完整图回答复用 9.11。纠错组为三个训练种子的均值。配对区间对 80 组图重采样 5,000 次，仅反映固定指令下字形和底图的变化。文字规划只有八条两步模板，不能把图组数当成独立的规划次数。","",
        "这是一项在已测面板上的机制诊断。单格裁图可检查教师是否能读对数字，不能证明这项能力能通过蒸馏转移给看完整图的学生。","",
        "[运行协议与完整提示](protocol.json) · [逐条规划](plans.csv) · [逐组输出](per_group.csv) · [完整统计](summary.json)"]
    if not x["syntax_valid"]:
        lines[lines.index("## 适用范围"):lines.index("## 适用范围")]=[
            "**截断警告**　12 个 token 内没有任何回答满足坐标格式，因此模型规划分支没有发起裁图。表中该分支的 0% 是流程失败，不能说明坐标推理全错。见[延长输出和格式复查](../phase913-01/report.md)。",""]
    return "\n".join(lines)+"\n"


def viewer(visits):
    boards=panel()
    outputs=predictions(boards)
    models={}
    lookup={(r["model"],r["id"],r["method"]):r for r in visits}
    for k in KEYS:
        model=[]
        for i,r in enumerate(boards):
            scores=measure(r,outputs[k,i,"route"])
            item=lookup[k,i,"planned"]
            q={label:[outputs[k,i,c][v] for v in EDITS] for c,label in LABEL.items()}
            tools={}
            for m,title in METHODS.items():
                t=lookup[k,i,m]
                tools[title]=[t["original"],t["edited"],t["pair"]]
            model.append(dict(q=q,tools=tools,action=item["model_plan"],ok=item["plan_ok"],
                         far=scores["outer"],hit=scores["pair"],
                         gain=not scores["pair"] and lookup[k,i,"center"]["pair"]))
        models[k]=model
    for r in boards:
        r.pop("images")
        r["coord"]=f"{r['target']//5+1},{r['target']%5+1}"
    data=json.dumps(dict(boards=boards,models=models),ensure_ascii=False,separators=(",",":"))
    template=(ROOT.parents[1]/"phase912_view.html").read_text(encoding="utf8")
    require(template.count("__PAYLOAD__")==1,"Template")
    return template.replace("__PAYLOAD__",data.replace("<","\\u003c"))


def build():
    x,rows,planners=analyze()
    return {"summary.json":json.dumps(x,indent=2),"report.md":markdown(x)+"\n[打开逐格交互复查](index.html)\n",
            "index.html":viewer(rows),
            "plans.csv":csv_text(planners),"per_group.csv":csv_text(rows)}


if __name__=="__main__":
    publish(ROOT,build())
