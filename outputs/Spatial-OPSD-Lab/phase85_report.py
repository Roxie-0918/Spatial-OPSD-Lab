"""Audit and score Phase 8.5 with the same object-level decoder as Phase 6.6."""
import argparse
import csv
import io
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from phase66_report import jsonl, score
from phase81 import check, csv_rows, read

LAB = Path(__file__).resolve().parent
REF = LAB/"runs/phase66-01"
MARKS = (0,32,128,256,512)
ORDERS = ("orig","swap")
GROUPS = {"focus":"集中训练的 7 题", "other":"其余 121 道训练题", "dev":"开发集"}
SIZES = {"focus":7, "other":121, "dev":32}


def audit(out):
    cfg = read(out/"config.json")
    old = read(REF/"config.json")
    dev = read(REF/"eval/verified.json")
    ver = read(out/"eval/verified.json")
    check(ver["dev_sha256"] == dev["dev_sha256"], "Development data mismatch")
    for k in ("model","torch","transformers","lr","seed","lora","train_sha256","initial_sha256",
              "orders","clip","optimizer","weight_decay","max_new_tokens","objective"):
        check(cfg[k]==old[k], k)
    check(cfg["marks"]==list(MARKS[1:]) and cfg["scenes_per_step"]==1, "Checkpoints or batch size")
    scenes=cfg["scenes"]
    check(len(set(scenes))==len(scenes)==7, "Seven unique scenes required")
    plan=read(out/"schedule.json")
    steps=read(out/"steps.json")
    check(len(steps)==len(plan)==MARKS[-1], "Incomplete run")
    rng=random.Random(cfg["seed"])
    for start in range(0,len(plan),7):
        block=list(scenes)
        rng.shuffle(block)
        check(plan[start:start+7]==block[:len(plan)-start], "Unexpected scene sampling")
    results={}
    tokens=0
    before=cfg["initial_sha256"]
    for i,(sid,rec) in enumerate(zip(plan,steps,strict=True),1):
        check((rec["id"],rec["step"])==(sid,i) and 0<rec["grad_norm"]<math.inf, "Step or gradient")
        rr=rec["rollouts"]
        check([(r["id"],r["order"]) for r in rr]==[(sid,o) for o in ORDERS], "Pair mismatch")
        count=sum(len(r["response_ids"]) for r in rr)
        check(count==rec["tokens"] and count>=2, "Token count")
        loss=sum(len(r["response_ids"])*r["mean_token_kl"] for r in rr)/count
        check(math.isfinite(loss) and loss>=-1e-5 and math.isclose(loss,rec["loss"],abs_tol=1e-6),
              "Reverse KL denominator")
        tokens+=count
        if i not in MARKS:
            continue
        tag=f"step{i}"
        info=read(out/tag/"summary.json")
        check(read(out/tag/"config.json")==dict(cfg,updates=i), "Checkpoint config")
        check(info["updates"]==i and info["tokens"]==tokens and info["reload_checked"] and
              0<=info["teacher_anchor_drift"]<=1e-6 and before==info["previous_sha256"] and
              before!=info["final_sha256"]==ver["weights"][tag], "Unexpected checkpoint")
        before=info["final_sha256"]
        results[i]=dict(exposures=dict(Counter(plan[:i])),tokens=tokens,
                        loss_last28=mean(r["loss"] for r in steps[i-28:i]),
                        peak_gib=info["peak_gib"],seconds=info["seconds"])
    return set(scenes),results


def reference():
    # Phase 6.8 preserves the option text and labels in its portable CSV.
    rows=[r for r in csv_rows(LAB/"runs/phase68-01/scores.csv") if r["arm"]=="base"]
    ref={(r["id"],r["order"]):r for r in rows}
    check(len(ref)==len(rows)==320,"Expected 320 distinct base answers")
    meta={}
    for (sid,o),r in ref.items():
        if o!="orig":
            continue
        s=ref[sid,"swap"]
        check((r["gold"],r["A"],r["B"],r["split"])==(s["gold"],s["B"],s["A"],s["split"])
              and r["A"]!=r["B"] and r["gold"] in (r["A"],r["B"]), "Invalid swap")
        meta[sid]=dict(options=[dict(name=r[t]) for t in "AB"],answer="A" if r["A"]==r["gold"] else "B")
    check(len(meta)==160,"Expected 160 scenes")
    return ref,meta


def predictions(out, focus):
    ref,meta=reference()
    expected={sid for sid in meta if ref[sid,"orig"]["split"]=="train"
              and all(float(ref[sid,o]["teacher_p_gold"])>.5 for o in ORDERS)
              and not all(int(ref[sid,o]["correct"]) for o in ORDERS)}
    check(focus==expected, "Not the seven baseline correction opportunities")
    data={}
    for step in MARKS:
        path=out/f"eval/step{step}.jsonl" if step else REF/"eval/epoch0.jsonl"
        by={}
        for raw in jsonl(path):
            sid,o=key=raw["id"],raw["order"]
            b=ref[key]
            check(key not in by and raw["split"]==b["split"], "Duplicate or wrong split")
            check((raw.get("arm")==f"step{step}" if step else raw["epoch"]==0), "Bad checkpoint key")
            r=score(dict(raw,epoch=step),meta[sid])
            check(r["gold"]==b["gold"] and r["A"]==b["A"] and r["B"]==b["B"] and
                  abs(r["teacher_p_gold"]-float(b["teacher_p_gold"]))<1e-10, "Teacher or label mismatch")
            if not step:
                check((r["predicted"],r["correct"])==(b["predicted"],int(b["correct"])) and
                      abs(r["p_gold"]-float(b["p_gold"]))<1e-10,"Changed historical baseline")
            group="focus" if sid in focus else ("dev" if raw["split"]=="dev" else "other")
            by[key]=dict(step=step,group=group,id=sid,order=o,A=r["A"],B=r["B"],gold=b["gold"],
                         answer=r["text"],prediction=r["predicted"],correct=r["correct"],
                         strict_correct=int(bool(r["correct"]) and r["p_gold"]>.5),tie=r["tie"],
                         p_gold=r["p_gold"],teacher_p_gold=r["teacher_p_gold"],
                         gray_p_gold=r["gray_p_gold"],kl=r["kl"])
        check(by.keys()==ref.keys(),"Missing predictions")
        data[step]=by
    return data


def summarize(rows,base):
    check(rows.keys()==base.keys(),"Unmatched comparison")
    ids=sorted({k[0] for k in rows})
    check(set(rows)=={(sid,o) for sid in ids for o in ORDERS},"Missing order")
    def both(rs,field):
        return {sid for sid in ids if all(rs[sid,o][field] for o in ORDERS)}
    old=both(base,"correct")
    now=both(rows,"correct")
    count=lambda field:sum(r[field] for r in rows.values())
    fixed=sum(r["correct"] and not base[k]["correct"] for k,r in rows.items())
    lost=sum(base[k]["correct"] and not r["correct"] for k,r in rows.items())
    return dict(n=len(ids),both=len(now),strict=len(both(rows,"strict_correct")),
                both_ids=sorted(now),gained=sorted(now-old),lost=sorted(old-now),
                correct=count("correct"),fixed_orders=fixed,lost_orders=lost,
                ties=count("tie"),invalid=sum(not r["prediction"] for r in rows.values()),
                p_gold=mean(r["p_gold"] for r in rows.values()),kl=mean(r["kl"] for r in rows.values()))


def analyze(data):
    result={}
    for group,n in SIZES.items():
        sub={i:{k:r for k,r in d.items() if r["group"]==group} for i,d in data.items()}
        result[group]={i:summarize(sub[i],sub[0]) for i in MARKS}
        check(all(s["n"]==n for s in result[group].values()),"Wrong group count")
    return result


def write_csv(rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return "\ufeff"+buf.getvalue()

def trajectory(out,data):
    from phase64_report import decode
    rows=[]
    seen=Counter()
    for rec in read(out/"steps.json"):
        sid=rec["id"]
        seen[sid]+=1
        d=dict(update=rec["step"],id=sid,visit=seen[sid],loss=rec["loss"])
        for r in rec["rollouts"]:
            o=r["order"]
            b=data[0][sid,o]
            pred,_=decode(r,[b["A"],b["B"]],"letter")
            d[o]=pred
            d[o+"_correct"]=int(pred==b["gold"])
        d["both"]=d["orig_correct"]*d["swap_correct"]
        rows.append(d)
    return rows


def report(scores,training,data,traces):
    final=MARKS[-1]
    f,other,dev=(scores[g][final] for g in GROUPS)
    ids=sorted(training[final]["exposures"])
    md=["# Phase 8.5　反复练 7 道错题后，学生改对了多少？","",
        "[逐题交互页](index.html) · [全部预测](scores.csv) · [每次训练前的回答](trajectory.csv) · [汇总](summary.json)","",
        f'第 {final} 步，7 道集中训练题中有 **{f["both"]}/7** 两次都答对，排除平局后为 **{f["strict"]}/7**。'
        f'其余 121 题中，原本双序都对的场景有 {len(other["lost"])} 道退步，新增 {len(other["gained"])} 道双序都对。'
        f'开发集由 {scores["dev"][0]["both"]}/32 变为 **{dev["both"]}/32**。',"",
        "## 1　同一条训练轨迹的四个检查点","",
        "双序都对指原题与换序都选中正确物体。严格双序还要求两次首位置的正确选项概率均超过 50%。"
        "改对和改错均相对训练前按排列统计，因此同一场景可贡献两次。","",
        "| 范围 | 更新步数 | 双序都对 | 严格双序 | 正确排列 | 改对 / 改错 | 平局 | 首位置平均 KL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group,title in GROUPS.items():
        for i in MARKS:
            s=scores[group][i]
            md.append(f'| {title} | {i} | {s["both"]}/{s["n"]} | {s["strict"]}/{s["n"]} | '
                      f'{s["correct"]}/{2*s["n"]} | {s["fixed_orders"]} / {s["lost_orders"]} | {s["ties"]} | {s["kl"]:.6f} |')
    md+=["","## 2　7 道题各自发生了什么？","",
         "每格为原题与换序中的较低正确项概率。它描述更难的那种问法。✓ 表示完整生成两次都判对，等于 50% 时仍可能因贪心解码得到正确答案。","",
         "| 题号 | 正确物体 | 训练前 | 32 步 | 128 步 | 256 步 | 512 步 | 训练出现次数 |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for sid in ids:
        cells=[]
        for i in MARKS:
            t=[data[i][sid,o] for o in ORDERS]
            cells.append(f'{min(x["p_gold"] for x in t):.2%}'+(" ✓" if all(x["correct"] for x in t) else ""))
        md.append(f'| {sid} | {data[0][sid,"orig"]["gold"]} | '+" | ".join(cells)+f' | {training[final]["exposures"][sid]} |')
    md+=["","## 3　其他题的得失","",
         "逐项列出相对基座新增、失去的双序正确场景。完整的选项、概率和回答见逐题页。","",
         "| 集合 | 更新步数 | 新增双序都对 | 失去双序都对 |","|---|---:|---|---|"]
    for group in ("other","dev"):
        for i in MARKS[1:]:
            s=scores[group][i]
            md.append(f'| {GROUPS[group]} | {i} | {"、".join(s["gained"]) or "无"} | {"、".join(s["lost"]) or "无"} |')
    md+=["","## 4　开发集改选与灰图对照","",
         "列出第 512 步相对基座改选的每个排列。百分比是首位置 A/B 内分配给原图正确选项的概率。灰图只用于观察偏好，灰图本身没有正确答案。","",
         "| 场景 | 排列 | 正确物体 | 基座 → 512 步生成 | 原图概率变化 | 灰图概率变化 |",
         "|---|---|---|---|---:|---:|"]
    changed=[]
    for key,r in sorted(data[final].items()):
        b=data[0][key]
        if r["group"]!="dev" or b["prediction"]==r["prediction"]:
            continue
        changed.append(r)
        order="原题" if r["order"]=="orig" else "换序"
        md.append(f'| {r["id"]} | {order} | {r["gold"]} | {b["answer"]} → {r["answer"]} | '
                  f'{b["p_gold"]:.2%} → {r["p_gold"]:.2%} | {b["gray_p_gold"]:.2%} → {r["gray_p_gold"]:.2%} |')
    if changed:
        fixes=[r for r in changed if r["correct"]]
        md+=["",f'改对的 {len(fixes)} 个排列中，正确项是 B 的有 {sum(r["gold"]==r["B"] for r in fixes)} 个，'
             f'换灰图后仍偏好原图正确项的有 {sum(r["gray_p_gold"]>.5 for r in fixes)} 个。'
             '仅凭这些改选不能区分字母偏好、物体名称偏好和视觉判断的影响。']
    else:
        md+=["","无开发集改选。"]
    md+=["","## 5　训练途中是否反复？","",
         "下表只统计每道题被抽到时，学生在当次更新之前生成的两个回答。不同题对应不同权重，不能用这里的次数代替统一检查点评分。","",
         "| 题号 | 首次双序都对时已更新的步数 | 本题出现时双序都对 | 最后八次出现中双序都对 |",
         "|---|---:|---:|---:|"]
    for sid in ids:
        visits=[r for r in traces if r["id"]==sid]
        first=next((r["update"]-1 for r in visits if r["both"]),"未出现")
        md.append(f'| {sid} | {first} | {sum(r["both"] for r in visits)}/{len(visits)} | {sum(r["both"] for r in visits[-8:])}/8 |')
    md+=["","## 复核与限制","",
         "- 事先用正确答案筛出教师在两种顺序首选都正确、基座至少错一次的 7 个训练场景。选题用过标签，损失未输入答案。此实验只诊断纠错和遗忘，不能作为无答案标签训练的成绩。",
         "- 每步同一张图问两次，原题与同步换序各一次。每 7 步打乱一轮，512 步合计 1024 条生成，每题出现 73 或 74 次。此前单题实验 nyu-0036 在第 102 步首次双序严格答对。不同训练总步数和每题出现次数不可直接等同。",
         "- 固定 Qwen3-VL-2B-Instruct，LoRA 仅训练末四层 q/v，rank 8、alpha 16。种子 42，AdamW 学习率 3e-5，裁剪 1。学生看 RGB，冻结教师额外看两件物体的深度。对学生在线生成的非 EOS token 计算全词表反向 KL，按有效 token 数平均。",
         "- 从同一初始化持续训练。所有检查点均重载权重，在全部 160 个原有场景上逐题贪心生成，按实际物体计分。基座复用 Phase 6.6 记录。其余 121 题本轮没有参与更新，仍属原训练集。开发集多次用于诊断，未在本轮使用 NYU 留出集或 BLINK 选模型。",
         "- 单个随机种子。开发集每题对应 3.125 个百分点。只报告观察值，不能据此断定泛化效果。","",
         "在项目目录运行 `python -B phase85_report.py runs/phase85-01 --check`，复算训练损失、预测和报告。需要 Pillow 和 NumPy，无需 GPU。"]
    return "\n".join(md)+"\n"


def generate(out):
    focus,training=audit(out)
    data=predictions(out,focus)
    scores=analyze(data)
    traces=trajectory(out,data)
    rows=[data[i][k] for i in MARKS for k in sorted(data[i])]
    summary=dict(training=training,scores=scores)
    template=(LAB/"phase85_view.html").read_text(encoding="utf-8")
    payload=dict(marks=MARKS,groups=GROUPS,rows=rows,**summary)
    page=template.replace("__PAYLOAD__",json.dumps(payload,ensure_ascii=False,allow_nan=False,
                                                  separators=(",",":")).replace("<","\\u003c"))
    return {"scores.csv":write_csv(rows),"trajectory.csv":write_csv(traces),
            "summary.json":json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
            "index.html":page,"report.md":report(scores,training,data,traces)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    files=generate(args.out)
    for name,content in files.items():
        path=args.out/name
        if args.check:
            check(path.read_text(encoding="utf-8")==content,"Unexpected file: "+name)
        else:
            path.write_bytes(content.encode("utf-8"))
    print("Phase 8.5 verified")
