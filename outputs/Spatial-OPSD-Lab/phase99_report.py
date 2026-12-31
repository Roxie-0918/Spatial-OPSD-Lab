"""Rebuild the locked Phase 9.9 contrasts and the training diagnostics offline."""
import json
from statistics import mean
from phase96_report import verified,decode,CORNERS,boot,interval,csv_text,publish
from phase98_report import measure
from phase99_design import ROOT,MODELS,SPEC,ARMS,SEEDS,VIEWS,require
from phase99_audit import training,check_panel

LABEL={"base":"基座","uniform":"均匀","spatial":"正向空间","inverse":"反向空间","correction":"教师纠错"}
END={0:"左上",2:"右上",6:"左下",8:"右下"}
COMPARISONS=[("correction","uniform"),("inverse","uniform"),("correction","inverse"),
             ("inverse","spatial"),("spatial","uniform"),("uniform","base")]


def group(arm):
    return ["base"] if arm=="base" else [arm+"-"+seed for seed in SEEDS]


def metric_rows(rec,raw):
    rows=[]
    for pair,r in zip(decode(rec,raw,VIEWS),rec,strict=True):
        result=measure(pair)
        for order in "HV":
            result[order+"_row"]=pair[order]["row"]
            result[order+"_target"]=pair[order]["target"]
        rows.append(dict(pos=r["places"][0],**result))
    return rows


def paired(data,a,b,metric):
    # Equal weight per image. Keep all predictions, interventions and seeds on
    # that image together; resample whole images within each of four endpoints.
    strata={j:[] for j in CORNERS}
    for i,r in enumerate(data["base"]):
        delta=mean(data[k][i][metric] for k in group(a))-mean(data[k][i][metric] for k in group(b))
        strata[r["pos"]].append(delta)
    require(all(len(x)==SPEC["n"]//4 for x in strata.values()),"Endpoint count")
    return boot(list(strata.values()),SPEC["bootstrap_seed"])


def transitions(left,right):
    require(len(left)==len(right) and all(a["pos"]==b["pos"] for a,b in zip(left,right)),"Unmatched")
    diffs=[a["both"]-b["both"] for a,b in zip(left,right)]
    return dict(gains=diffs.count(1),losses=diffs.count(-1),net=sum(diffs))


def analyze():
    rec=check_panel()
    train,exposure,teacher=training()
    data={}
    detail=[]
    predictions={}
    for key in MODELS:
        raw=verified(ROOT,key,"base" if key=="base" else train[key]["weights"])
        predictions[key]=[q["raw"] for q in raw]
        data[key]=metric_rows(rec,raw)
        detail.extend(dict(model=key,id=i,**row) for i,row in enumerate(data[key]))
    metrics=[k for k in data["base"][0] if k!="pos"]
    means={k:{m:100*mean(r[m] for r in rows) for m in metrics} for k,rows in data.items()}
    rates={a:{m:mean(means[k][m] for k in group(a)) for m in metrics} for a in LABEL}
    endpoints=[]
    for a in LABEL:
        for pos in CORNERS:
            rows=[r for k in group(a) for r in data[k] if r["pos"]==pos]
            endpoints.append(dict(arm=a,pos=pos,**{m:100*mean(r[m] for r in rows) for m in metrics}))
    contrasts={f"{a}-{b}":{m:paired(data,a,b,m) for m in ("both","target","row","robust")} for a,b in COMPARISONS}
    flips=[dict(arm=a,seed=s,**transitions(data[a+"-"+s],data["uniform-"+s]))
           for a in ARMS if a!="uniform" for s in SEEDS]
    alloc={}
    for arm in ARMS:
        rows=[x for x in exposure if x["model"] in group(arm)]
        alloc[arm]={f:mean(x[f] for x in rows) if all(x[f] is not None for x in rows) else None
                    for f in rows[0] if f!="model"}
    subsets={}
    for arm in LABEL:
        subsets[arm]={}
        for name,positions in (("focus",(2,6)),("other",(0,8))):
            block=[v for v in endpoints if v["arm"]==arm and v["pos"] in positions]
            subsets[arm][name]={m:mean(v[m] for v in block) for m in metrics}
    matched=[]
    for seed in SEEDS:
        a,b="correction-"+seed,"inverse-"+seed
        changed=[i for i,(u,v) in enumerate(zip(predictions[a],predictions[b],strict=True)) if u!=v]
        matched.append(dict(seed=seed,changed=len(changed),original_changed=sum(i%3==0 for i in changed),
                            **transitions(data[a],data[b])))
    return dict(rates=rates,per_model=means,contrasts=contrasts,changes=flips,by_endpoint=endpoints,subsets=subsets,matched=matched,
                allocation=alloc,teacher=teacher,training=train),detail,exposure


def markdown(x):
    r=x["rates"]
    primary=x["contrasts"]["correction-uniform"]["both"]
    if primary[1]>0:
        verdict="本批留出图上观察到正向差异。"
    elif primary[2]<0:
        verdict="本批留出图上观察到负向差异。"
    else:
        verdict="区间包含零，未确认提升，也不能据此断言两种训练等效。"
    names=("both","h","v","target","row","keep","robust")
    def rate(z):
        return "|".join(f"{z[k]:.2f}" for k in names)
    def fmt(v):
        return "—" if v is None else f"{v:.3f}"
    teacher=x["teacher"]
    n=SPEC["n"]
    lines=["# Phase 9.9　优先学习定位困难的题，能改善留出表现吗？","",
      f"**预设主比较**　在 {n} 张新图上，两种顺序都答对的比例为教师纠错 {r['correction']['both']:.2f}%，均匀蒸馏 {r['uniform']['both']:.2f}%。差值 **{interval(primary)}** 个百分点（95% 区间）。{verdict}","",
      "## 1　新图上的四组对照","",
      "表 1　每组先统计各训练种子的结果再取均值，基座只跑一次。单位 %。","",
      "|方法|双序都对 ↑|水平优先|垂直优先|跟随目标 ↑|跟随同行错误角 ↓|换错角保持正确 ↑|六答全对 ↑|",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in LABEL:
        lines.append(f"|{LABEL[a]}|{rate(r[a])}|")
    lines+=["","每张底图有原图、只替换正确角、只替换同行错误角三个版本。各自用两种等价指令自由生成，最多 6 个 token。主指标只看原图两次都答对。跟随要求两次都输出被替换位置当时的数字，保持正确要求换错角前后都答对，分母均保留全部底图。六答全对还要求两种顺序下三个版本都正确。","",
        "表 2　同一底图上的配对差值，单位为百分点。仅第一行双序都对是主检验。","",
        "|比较|双序都对|跟随目标|跟随同行错误角|六答全对|","|---|---:|---:|---:|---:|"]
    for a,b in COMPARISONS:
        d=x["contrasts"][a+"-"+b]
        lines.append("|"+LABEL[a]+" − "+LABEL[b]+"|"+"|".join(interval(d[m]) for m in ("both","target","row","robust"))+"|")
    lines+=["","先在同一底图上对三个种子的差值取均值，再按四个终点分层，每层有放回抽取 30 张底图，共 5,000 轮。区间反映这批指令和字形的抽样差异，不包括重新训练的全部不确定性。未校正次要比较的多重性。","",
        "表 3　同种子逐图配对。新增和丢失均相对均匀组，按双序都对计数。","",
        "|方法|种子|答对 / 120|新增|丢失|净变化|","|---|---:|---:|---:|---:|---:|"]
    for change in x["changes"]:
        a,s=change["arm"],change["seed"]
        count=round(x["per_model"][a+"-"+s]["both"]*n/100)
        lines.append(f"|{LABEL[a]}|{s}|{count}|{change['gains']}|{change['losses']}|{change['net']:+d}|")
    extra=x["contrasts"]["correction-inverse"]["both"]
    pairs=x["matched"]
    lines+=["",f"在反向空间分数上加教师可靠度，双序正确率变化为 {interval(extra)} 个百分点。该对照考察教师信号在反向加权基础上的增量。","",
        f"逐项比对三个种子的 {n*6*len(SEEDS):,} 条对应回答，两个方法有 {sum(y['changed'] for y in pairs)} 条不同，其中原图回答有 {sum(y['original_changed'] for y in pairs)} 条不同。按双序都对计分，教师纠错相对反向组新增 {sum(y['gains'] for y in pairs)} 个图与种子的组合，同时丢失 {sum(y['losses'] for y in pairs)} 个。","",
        "## 2　门控改变了什么？","",
        "学生看原图和移动指令。教师是关闭 LoRA 的同一基座，看原图和由指令算出的行列。对模型分别遮白四个角，用总变差距离 TV 衡量与未遮挡分布的差异。","",
        "- 正向空间分数 S 为遮白目标角的 TV 减另外三角 TV 的均值。反向组按 (1 − S) / 2 排序，学生越不依赖正确位置，优先级越高。",
        "- 教师可靠度 R 为最高 token 概率 × 遮白目标 TV × (1 − 另外三角 TV 均值)。纠错组按 R × (1 − S) / 2 排序。这是无标签代理信号，不能保证教师正确。",
        "- 四条回答在每步中按分数从小到大分配 0.5 至 1.5 的权重，并列取平均，批内均值为 1。均匀组权重恒为 1。只对学生原图首个回答位置的全词表反向 KL 反传。","",
        f"训练完成后核对 240 张训练图，教师答对 {teacher['correct']} 张，答错 {teacher['wrong']} 张。两类的平均 R 分别为 {fmt(teacher['correct_trust'])}、{fmt(teacher['wrong_trust'])}。教师错题较少。正确数字用于构图与事后审计，未传入训练损失或门控。","",
        "表 4　逐步用当时的学生首 token 划分训练样本，再按种子取均值。两类难题指右→上、左→下。","",
        "|方法|教师对学生错的平均题数|教师对学生错权重|都对权重|教师错权重|两类难题权重|","|---|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        row=x["allocation"][a]
        lines.append("|"+LABEL[a]+"|"+f"{row['fixable']:.1f}|"+"|".join(fmt(row[k]) for k in
               ("fix_weight","solved_weight","teacher_error_weight","difficult_weight"))+"|")
    diag=x["allocation"]["correction"]
    lines+=["",f"固定纠错组每步的学生状态，去掉 R 后，三个种子共 180 步中有 {round(diag['rank_changes']*3)} 步会改变权重分配。其他步骤虽然原始分数可能变化，但批内名次不变。各组学生随训练变化，错题集合也在变化，表 4 只能说明权重分配，不直接解释测试集因果效应。","",
        "## 3　分终点检查与实验边界","",
        "表 5　按 9.6 观察到的困难方向拆分，各 60 张。先水平和先垂直两列只看右上与左下。单位 %。","",
        "|方法|右上和左下双序都对|左上和右下双序都对|先水平正确|先垂直正确|","|---|---:|---:|---:|---:|"]
    for a,sub in x["subsets"].items():
        z=sub["focus"]
        lines.append(f"|{LABEL[a]}|{z['both']:.2f}|{sub['other']['both']:.2f}|{z['h']:.2f}|{z['v']:.2f}|")
    lines+=["","表 6　描述性拆分，每个终点 30 张。H 表示先水平，V 表示先垂直。单位 %。","",
        "|方法|终点|双序都对|H 跟随同行错误角|V 跟随同行错误角|","|---|---|---:|---:|---:|"]
    for row in x["by_endpoint"]:
        lines.append(f"|{LABEL[row['arm']]}|{END[row['pos']]}|{row['both']:.2f}|{row['H_row']:.2f}|{row['V_row']:.2f}|")
    new=[v for k,v in x["training"].items() if k.startswith(("inverse-","correction-"))]
    lines+=["","9.8 的均匀、正向空间两组共六个末步检查点直接复用。本轮从相同初始化训练六个新适配器，模型为 Qwen3-VL-2B-Instruct，LoRA 仅挂最后八层 q/v，秩 8，alpha 16。每个适配器用相同 120 对训练图，批量 4，60 次 AdamW 更新，学习率 0.0001，权重衰减 0，裁剪阈值 1。三个种子为 913、916、917。教师可靠度需要一次额外的遮挡预计算，更新预算相同，实际耗时不同。","",
        f"在第 1 步和每 10 步固定当前学生，对比同一次更新的均匀梯度和实际裁剪后梯度。六个新模型共抽检 {sum(v['checks'] for v in new)} 次，夹角超过 1° 的有 {sum(v['changed'] for v in new)} 次。这里比较的是梯度方向，不是 AdamW 最终参数变化。","",
        f"新模型的教师锚点最大漂移 {max(v['drift'] for v in new):.3g}，训练更新阶段 PyTorch 显存分配峰值 {max(v['peak'] for v in new):.2f} GiB。权重保存后逐值重载。测试生成 {n*len(MODELS)*6:,} 条，全部模型使用同一批次顺序。底图使用 1,200 个新手写字形，与前序 9,200 个字形哈希互斥。固定 3×3 布局和八条指令，不能据此推断新布局、长序列或真实照片上的效果。","",
        "[协议](protocol.json) · [逐图计分](per_board.csv) · [训练审计](training.csv) · [分种子权重](exposure.csv) · [原始预测示例](correction-913.csv) · [完整统计](summary.json)"]
    return "\n".join(lines)+"\n"


def build():
    results,rows,exposure=analyze()
    return {"summary.json":json.dumps(results,indent=2),"report.md":markdown(results),
            "training.csv":csv_text(list(results["training"].values())),"exposure.csv":csv_text(exposure),
            "per_board.csv":csv_text(rows)}


if __name__=="__main__":
    publish(ROOT,build())
