"""Evaluate precomputed label-free flags against NYU answers, after inference."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from phase61_probe import DATA, ROOT, ORDERS, THRESHOLD, measure


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(out,split,info):
    source=DATA/(split+".jsonl")
    if hashlib.sha256(source.read_bytes()).hexdigest()!=info[split+"_sha256"] or info["threshold"]!=THRESHOLD:
        raise ValueError("Protocol changed")
    rows=read_csv(out/(split+".csv"))
    ids=[Path(json.loads(line)["images"][0]).stem for line in source.read_text(encoding="utf-8").splitlines()]
    if ids!=[r["id"] for r in rows] or len(set(ids))!=len(rows):
        raise ValueError("Missing, duplicate or reordered examples")
    for r in rows:
        for key,value in r.items():
            if key!="id" and not key.endswith("_choice"):
                r[key]=float(value)
        if any(not math.isclose(r[k],v,abs_tol=1e-12) for k,v in measure(r).items()):
            raise ValueError("Inconsistent scores")
        for m in (*ORDERS,"student","student_swap","gray","teacher_gray","wrong"):
            p=r[m+"_pa"]
            if int(p==.5)!=r[m+"_tie"] or (p!=.5 and ("A" if p>.5 else "B")!=r[m+"_choice"]):
                raise ValueError("Invalid choice after mapping")
        r["confidence"]=max(r["teacher_pa"],1-r["teacher_pa"])
    return rows


def masks(rows):
    selected=[r for r in rows if r["keep"]]
    depth=[r for r in rows if r["depth_support"]>=THRESHOLD]
    # 同覆盖率比较，不用正确答案或教师特权数值大小排序。
    top=lambda k,n:sorted(rows,key=lambda r:(-r[k],r["id"]))[:n]
    return {"全量":rows, "四种排列稳定":[r for r in rows if r["stable"]],
            "深度支持≥10pp":depth,
            "两项都满足":selected, "未入选":[r for r in rows if not r["keep"]],
            "与双条件等量 · 高置信度":top("confidence",len(selected)),
            "与双条件等量 · 高 KL":top("reverse_kl",len(selected)),
            "与深度组等量 · 高置信度":top("confidence",len(depth)),
            "与深度组等量 · 高 KL":top("reverse_kl",len(depth)),
            "与深度组等量 · 学生灰图变化大":top("student_visual",len(depth)),
            "与深度组等量 · 教师灰图变化大":top("teacher_visual",len(depth))}


def correct(r,m):
    return r[m+"_choice"]==r["gold"]


def compare(rows):
    s=sum(correct(r,"student") for r in rows)
    t=sum(correct(r,"teacher") for r in rows)
    return dict(n=len(rows),student=s,teacher=t,
                fixed=sum(not correct(r,"student") and correct(r,"teacher") for r in rows),
                hurt=sum(correct(r,"student") and not correct(r,"teacher") for r in rows),
                both_wrong=sum(not correct(r,"student") and not correct(r,"teacher") for r in rows),
                kl_sum=sum(r["reverse_kl"] for r in rows))


def summarize(rows,groups,ids):
    kinds=["student","gray","student_swap","teacher","teacher_gray","wrong","swap","lines","both"]
    counts={m:dict(correct=sum(correct(r,m) for r in rows),ties=int(sum(r[m+"_tie"] for r in rows)),
                   nonletter=sum(r[m+"_first"] not in ids for r in rows)) for m in kinds}
    shifts={}
    for a,b in [("student","gray"),("teacher","teacher_gray"),("teacher","wrong"),
                ("teacher","swap"),("teacher","lines"),("teacher","both"),("student","student_swap")]:
        v=[abs(r[a+"_pa"]-r[b+"_pa"]) for r in rows]
        shifts[a+"_"+b]=dict(mean=statistics.mean(v),median=statistics.median(v),
                             flips=sum(r[a+"_choice"]!=r[b+"_choice"] for r in rows),
                             large=sum(x>=THRESHOLD for x in v))
    return dict(conditions=counts,shifts=shifts,groups={k:compare(g) for k,g in groups.items()})


def report(out):
    info=json.loads((out/"run.json").read_text(encoding="utf-8"))
    splits={k:load(out,k,info) for k in ("train","dev")}
    groups={k:masks(rows) for k,rows in splits.items()}
    # 在第一次读取评分标签之前落盘，不把任何 gold、正确性或开发集样本写入候选名单。
    flags={r["id"]:int(r["keep"]) for r in splits["train"]}
    (out/"candidate-mask.json").write_text(json.dumps(flags,indent=2),encoding="utf-8")
    depth_flags={r["id"]:int(r["depth_support"]>=THRESHOLD) for r in splits["train"]}
    (out/"depth-mask.json").write_text(json.dumps(depth_flags,indent=2),encoding="utf-8")
    examples=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))["examples"]
    meta={e["id"]:e for e in examples}
    if len(meta)!=160 or len({r["scene"] for r in examples})!=160:
        raise ValueError("Invalid scene split")
    for split,rows in splits.items():
        for r in rows:
            item=meta[r["id"]]
            if item["split"]!=split:
                raise ValueError("Unexpected split")
            r["gold"]=item["answer"]
    prior=ROOT/"runs/nyu-dev-compare-01"
    ref={(r["id"],r["model"]):r["choice"] for r in read_csv(prior/"dev.csv")}
    ref_swap={r["id"]:r["old_swap"] for r in read_csv(prior/"teacher-check.csv")}
    matches=sum(int(r["teacher_choice"]==ref[(r["id"],"teacher")])+
                int(r["student_choice"]==ref[(r["id"],"base")])+
                int(r["swap_choice"]==ref_swap[r["id"]]) for r in splits["dev"])
    stats={split:summarize(rows,groups[split],info["ids"]) for split,rows in splits.items()}
    stats["dev_matched_generation"]=matches
    (out/"summary.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# Phase 6.1 · 教师可靠性与视觉依赖", "",
           "冻结 Qwen3-VL-2B-Instruct，比较第一个回答位置。先用图像、题面、教师深度说明和模型分布产生候选掩码，再读取答案核对。无权重更新。","",
           "[交互式逐题对照](index.html) · [原始训练集分数](train.csv) · [原始开发集分数](dev.csv) · [两项同时满足](candidate-mask.json) · [仅深度支持度达标](depth-mask.json)", "",
           "## 如何读表","",
           "- 学生看原图和问题，教师额外看两个物体的真实深度。灰图替换全部画面，教师灰图仍有真实深度。交换深度仅对调两个数值。",
           "- 只换选项、只换说明行、二者一起换时，物体与正确深度仍一一对应。把字母重新映射到原物体后比较。四次都严格偏好同一物体才算稳定，平局不算稳定。",
           "- p 是两个选项内归一化的概率。深度支持度是真深度和交换深度两种条件下，对教师原先选中物体的 p 之差。pp 表示百分点。入选要求稳定且支持度 ≥10pp。此探索性规则不使用答案。",
           "- 原图与灰图的 p 变化是输入敏感性，不能单独证明推理正确。KL 为原图学生到真实深度教师的首位置全词表反向 KL。Δ 列沿用原学生首 token 的全词表自然对数概率差。",
           f"- 在开发集上，学生、教师和只换选项教师与前一轮自由生成的选择共一致 {matches}/96 次。开发集在之前已使用，只能用于探索。", ""]
    for split,title in [("dev","开发集"),("train","训练集")]:
        stat=stats[split]
        rows=splits[split]
        lines.extend([f"## {title} · {len(rows)} 个独立场景","",
                      "| 条件 | 答对 | A/B 平局 | 首选 token 非字母 |","|---|---:|---:|---:|"])
        names=["学生","学生灰图","学生换选项","教师","教师灰图","教师交换深度","教师换选项","教师换说明行","教师同步换序"]
        for label,v in zip(names,stat["conditions"].values()):
            lines.append(f"| {label} | {v['correct']} | {v['ties']} | {v['nonletter']} |")
        lines.extend(["","| 干预 | 改选物体 | 概率变化绝对值均值 | 中位数 | 变化≥10pp |","|---|---:|---:|---:|---:|"])
        names=["学生换灰图","教师换灰图","教师交换深度","教师换选项","教师换说明行","教师同步换序","学生换选项"]
        for label,v in zip(names,stat["shifts"].values()):
            lines.append(f"| {label} | {v['flips']} | {100*v['mean']:.2f}pp | {100*v['median']:.2f}pp | {v['large']} |")
        lines.extend(["","| 筛选 | 题数 | 学生对 | 教师对 | 学生错、教师对 | 学生对、教师错 | 两者都错 | KL 占比 |","|---|---:|---:|---:|---:|---:|---:|---:|"])
        for label,g in stat["groups"].items():
            share=g["kl_sum"]/stat["groups"]["全量"]["kl_sum"]
            lines.append(f"| {label} | {g['n']} | {g['student']} | {g['teacher']} | {g['fixed']} | {g['hurt']} | {g['both_wrong']} | {share:.1%} |")
        lines.extend(["","入选覆盖率和 KL 占比描述筛选保留的信息量。各组比较的是同一批题上教师和学生的选择，不代表训练收益。等量对照按各自指标降序排列，同分按题号排列。与深度组等量的对照为看完首次结果后追加。",""])
    lines.extend(["## 逐题结果","", "下表优先展示教师与学生不一致的题。灰图变化列为绝对值，深度支持列保留方向。点题号查看照片。","",
                  "| 集合 | 图片 | 正解 | 学生 | 教师 | 稳定 | 深度支持 | 学生灰图变化 | 教师灰图变化 | KL | 入选 |",
                  "|---|---|---|---|---|---|---:|---:|---:|---:|---|"])
    for split in ("dev","train"):
        for r in sorted(splits[split],key=lambda x:(x["student_choice"]==x["teacher_choice"],-x["reverse_kl"])):
            k=r["id"]
            mark=lambda key:"是" if r[key] else "否"
            lines.append(f"| {split} | [{k}](../nyu-128/images/{k}.png) | {r['gold']} | {r['student_choice']} | {r['teacher_choice']} | {mark('stable')} | {r['depth_support']*100:+.2f} | {100*r['student_visual']:.2f} | {100*r['teacher_visual']:.2f} | {r['reverse_kl']:.5g} | {mark('keep')} |")
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    cases={k:{r["id"]:dict(r,options=meta[r["id"]]["options"]) for r in rows} for k,rows in splits.items()}
    template=(ROOT/"phase61_view.html").read_text(encoding="utf-8")
    payload=json.dumps(cases,ensure_ascii=False).replace("<",r"\u003c")
    (out/"index.html").write_text(template.replace("__CASES__",payload),encoding="utf-8")
    print("\n".join(lines[:89]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    report(parser.parse_args().out.resolve())
