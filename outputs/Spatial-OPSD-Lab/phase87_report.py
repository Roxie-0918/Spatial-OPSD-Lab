"""Offline paired evaluation of the frozen and fixed calibration rules and training trajectory."""
import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from phase86_report import load, csv_rows, score, validate_pair, compare, STARTS
from phase87_lock import (ARMS, ORDERS, EPS, INPUT, OUT, LAB, decide, margin,
                          read, require, sha, verify)

NEW = LAB/"runs/phase88-01"
TRAJ = LAB/"runs/phase89-01"
GROUPS = {"dev":"开发", "nyu":"旧留出", "blink":"BLINK", "new":"新场景", "contrast":"同题换图"}
STEPS = ("base","step32","step128","step256","step512")


def enrich(data, lock):
    meta = read(NEW/"verified.json")
    require(meta["step512"]==lock["adapter"] and sha(OUT/"lock.json")==meta["lock_sha256"]
            and sha(NEW/"scores.csv")==meta["scores_sha256"] and meta["excluded"]==176,"Input mismatch")
    seen = {i for _,g,i,_ in data if g!="blink"}
    images, challenge = {}, defaultdict(list)
    for r in csv_rows(NEW/"scores.csv"):
        key = arm,g,i,o = tuple(r[k] for k in ("arm","group","id","order"))
        require(key not in data and i not in seen and arm in ARMS and g in ("new","contrast") and o in ORDERS,key)
        require(images.setdefault(i,r["image_sha256"])==r["image_sha256"],i)
        for v in ("rgb","gray"):
            r[v] = score(r,r,v)
        data[key] = r
        if g=="contrast":
            challenge[arm,o,r["pair"]].append(r)
    require(len(set(images.values()))==len(images)==meta["fresh"]+meta["contrast"],"Duplicated scenes")
    for g,n in (("new",meta["fresh"]),("contrast",meta["contrast"])):
        ids = {i for _,h,i,_ in data if g==h}
        require(len(ids)==n and sum(data["base",g,i,"orig"]["gold"]=="A" for i in ids)==n//2,g)
        for i in ids:
            for arm in ARMS:
                validate_pair(*(data[arm,g,i,o] for o in ORDERS))
            for o in ORDERS:
                require(all(data["base",g,i,o][k]==data["step512",g,i,o][k] for k in ("A","B","gold","pair")),i)
    require(len(challenge)==2*meta["contrast"],"Unpaired")
    for key,rows in challenge.items():
        require(len(rows)==2 and {r["gold"] for r in rows}==set("AB")
                and all(rows[0][k]==rows[1][k] for k in ("A","B","gray_raw","gray_32","gray_33")),key)
    return data


def decisions(rows, strength):
    raw = strength is None
    orig,swap = rows
    vals = [margin(r,strength or 0) for r in rows]
    choices = [r["rgb_choice"] if raw else decide(m,r["rgb_choice"]) for m,r in zip(vals,rows)]
    ties = [r["rgb"]["tie"] if raw else abs(m)<=EPS for m,r in zip(vals,rows)]
    # Align object identity first. A in the swapped NYU question refers to B in the original.
    aligned = vals[1] if orig["A"]==swap["A"] else -vals[1]
    avg = (vals[0]+aligned)/2
    return choices, ties, avg, decide(avg,choices[0])


def analyze(data,lock):
    summary,table = {},[]
    for g in GROUPS:
        ids = sorted({i for _,h,i,_ in data if h==g})
        result = summary[g] = {"n":len(ids)}
        for arm in ARMS:
            scores = result[arm] = {}
            for mode,lam in (("greedy",None),("zero",0),("selected",lock["weight"]),("full",1)):
                counts = Counter()
                correct = set()
                for i in ids:
                    rows = [data[arm,g,i,o] for o in ORDERS]
                    choices,ties,avg,pooled = decisions(rows,lam)
                    good = [r["gold"]==c for r,c in zip(rows,choices)]
                    if all(good):
                        correct.add(i)
                    counts.update(dict(orig=good[0],swap=good[1],both=all(good),unstable=good[0]!=good[1],
                                   strict=all(good) and not any(ties),tied=any(ties),
                                   gray_both=all(r["gray_choice"]==r["gold"] for r in rows),
                                   pooled=pooled==rows[0]["gold"],pool_ties=abs(avg)<=EPS,
                                   changed=sum(c!=r["rgb_choice"] for r,c in zip(rows,choices))))
                    if mode!="greedy":
                        table.append(dict(group=g,id=i,pair=rows[0].get("pair",""),arm=arm,rule=mode,weight=lam,
                             A=rows[0]["A"],B=rows[0]["B"],gold=rows[0]["gold"],swap_gold=rows[1]["gold"],
                             generated="".join(r["rgb_choice"] for r in rows),gray="".join(r["gray_choice"] for r in rows),
                             rescored="".join(choices),both=int(all(good)),tie=int(any(ties)),
                             orig_margin=round(margin(rows[0],lam),9),swap_margin=round(margin(rows[1],lam),9),
                             aligned_mean=round(avg,9),joint_choice=pooled,joint_correct=int(pooled==rows[0]["gold"])))
                scores[mode] = dict(counts)
                scores[mode]["ids"] = sorted(correct)
                if mode in ("selected","full"):
                    scores[mode]["vs_zero"] = compare(set(scores["zero"]["ids"]),correct)
        result["training_change"] = {m:compare(set(result["base"][m]["ids"]),set(result["step512"][m]["ids"]))
                                     for m in result["base"]}
    return summary,table


def trajectory(data):
    meta = read(TRAJ/"verified.json")
    require(sha(TRAJ/"scores.csv")==meta["scores_sha256"] and
            meta["weights"]==read(INPUT.parent/"phase85-01/eval/verified.json")["weights"] and
            meta["blink_sha256"]==read(INPUT/"protocol.json")["blink_sha256"],"Check trajectory provenance")
    blink = {(arm,i,o):r for (arm,g,i,o),r in data.items() if g=="blink"}
    ids = sorted({i for arm,i,o in blink})
    for r in csv_rows(TRAJ/"scores.csv"):
        key = arm,i,o = r["arm"],r["id"],r["order"]
        require(arm in STEPS[1:-1] and key not in blink and r["group"]=="blink" and
                r["gold"]==blink["base",i,o]["gold"],key)
        for view in ("rgb","gray"):
            c = r[view+"_choice"]
            require(c in STARTS and r[view+"_first"] in STARTS[c] and r[view+"_raw"] in
                    (c,c+" is closer",f"({c}) {c} is closer",f"({c})"),(key,view,r[view+"_raw"]))
        blink[key] = r
    require(len(blink)==124*2*5,"Missing trajectory samples")
    train = csv_rows(INPUT.parent/"phase85-01/scores.csv")
    groups = {}
    for arm in STEPS:
        step = "0" if arm=="base" else arm[4:]
        focus = [r for r in train if r["group"]=="focus" and r["step"]==step]
        require(len(focus)==14,step)
        stats = groups[arm] = {"focus":sum(all(r["correct"]=="1" for r in focus if r["id"]==i)
                                           for i in {r["id"] for r in focus})}
        right = []
        for o in ORDERS:
            d = [blink[arm,i,o] for i in ids]
            right.append({r["id"] for r in d if r["rgb_choice"]==r["gold"]})
            stats[o] = dict(correct=len(right[-1]),rgb_A=sum(r["rgb_choice"]=="A" for r in d),
                            gray_A=sum(r["gray_choice"]=="A" for r in d),
                            format=sum(r["rgb_first"] in ("4346","5349") for r in d))
        stats.update(both=len(right[0]&right[1]),unstable=len(right[0]^right[1]))
    return groups


def csv_text(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return "\ufeff"+f.getvalue()


def placebo(data,g,arm,reps=2000):
    """Exploratory control. Reassign an entire pair together, with no self matches."""
    import random
    from statistics import mean
    rng = random.Random(8810)
    pairs = [[data[arm,g,i,o] for o in ORDERS] for i in sorted({i for _,h,i,_ in data if h==g})]
    n = len(pairs)
    require(n>1,"No alternative scene")
    gray = [[r["gray"]["margin"] for r in pair] for pair in pairs]
    center = [mean(x[o] for x in gray) for o in range(2)]

    def both(pair, correction):
        return all(decide(r["rgb"]["margin"]-m,r["rgb_choice"])==r["gold"]
                   for r,m in zip(pair,correction))

    matched = sum(both(pair,m) for pair,m in zip(pairs,gray))
    global_count = sum(both(pair,center) for pair in pairs)
    matrix = [[int(both(pair,m)) for m in gray] for pair in pairs]
    counts = []
    for _ in range(reps):
        # Uniform random permutations, reject fixed points. RNG order independent of the model.
        while True:
            indices = sorted(range(n),key=lambda _:rng.random())
            if all(i!=j for i,j in enumerate(indices)):
                break
        counts.append(sum(matrix[i][j] for i,j in enumerate(indices)))
    counts.sort()
    return dict(n=n,matched=matched,global_count=global_count,reps=reps,seed=8810,
                shuffle_mean=round(mean(counts),4), interval=[counts[reps*25//1000],counts[reps*975//1000-1]],
                at_least_matched=sum(x>=matched for x in counts),histogram=dict(sorted(Counter(counts).items())))


def report(lock,s,t,trace,controls):
    lines = ["# 灰图校正能让学生更稳定地答对吗？","",
        "[交互对照](index.html) · [逐题分数](decisions.csv) · [参数锁定记录](lock.json) · [训练过程](trajectory.csv)","",
        "## Phase 8.7　只在开发集选校正强度","",
        "固定 512 步 LoRA。每道题分别对原图和同尺寸纯灰图计算首位置 A 对 B 的对数概率比，用原图分数减去 λ 倍的灰图分数。"
        "例如原图略偏 A、灰图更偏 A，完全扣除灰图偏好后，可能改选 B。若文字本身包含有用信息，扣除它也可能引入错误。","",
        "表 1　NYU 开发集上的候选强度，按双序都对、单次正确总数、较小强度依次择优。","",
        "| λ | 双序都对 / 32 | 单次正确 / 64 |","|---:|---:|---:|"]
    for row in lock["grid"]:
        lines.append(f"| {row['weight']:.1f} | {row['both']} | {row['single']} |")
    lines += ["",f"锁定 λ = **{lock['weight']:.1f}**。逐个留出开发场景重新选参，32 次的选择次数为 {lock['loo_weights']}。"
             "两种模型共用选定值。λ=1 为预先指定的完全扣除对照，不能根据新测试表现把它改称开发集最优。","",
             "每个字母把裸字母与带左括号的首 token 概率相加。分数绝对值不超过 10⁻⁸ 时沿用原图生成选项。"
             "λ=0 仍是首位重打分，可能与实际生成不同。下文把两者分开统计。","",
             "## Phase 8.8　用新场景验证","",
             "锁定参数后，用种子 87 从 NYU Depth V2 中排除原有 176 个场景，按既有深度与实例筛选标准构造 64 题，每场景一题。"
             "另选 8 个不重叠场景构成 4 对同题换图测试。训练、推理均未使用这些新题的答案进行参数更新。"
             "NYU 为本项目从公开数据构造的任务，旧留出集与 BLINK 在过去阶段已经查看过。","",
             "表 2　按题统计双序都对。每行独立比较同一个模型的不同决策规则。","",
             "| 数据 | 模型 | 题数 | 实际生成 | λ=0 | 开发集所选 | λ=1 | 完全扣除新增 / 失去 | 配对 p |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g,v in s.items():
        for arm in ARMS:
            x = v[arm]
            c = x["full"]["vs_zero"]
            lines.append(f"| {GROUPS[g]} | {arm} | {v['n']} | {x['greedy']['both']} | {x['zero']['both']} | "
                         f"{x['selected']['both']} | {x['full']['both']} | +{len(c['gained'])} / −{len(c['lost'])} | {c['paired_p']:.3f} |")
    lines += ["","p 值来自双侧精确 McNemar 检验，λ=1 与 λ=0 逐题比较，未校正多重比较。换序不会使样本量翻倍。"
              "同题换图的两张图有关联，其检验仅供描述。","",
              "原图实际生成在新场景上的双序答对数没有净增加。nyu-0275 的原序从门改为沙发，改对。"
              "nyu-0970 的换序从门改为斗柜，改错。完全扣除灰图分数时，基座也有收益，无法把这部分收益归给蒸馏。","",
              "表 3　同题换图。每对保持物体名称、题面和选项不变，最近物体相反。每格两个字母依次对应两张图，展示原顺序的实际生成。","",
              "| 物体 A / B | 图片编号 | 正解 | 基座 | 512 步 | 512 步灰图 |","|---|---|---|---|---|---|"]
    for key in sorted({r["pair"] for r in t if r["pair"]}):
        a,b = [sorted([r for r in t if r["pair"]==key and r["arm"]==arm and r["rule"]=="zero"],
                      key=lambda r:r["gold"]) for arm in ARMS]
        lines.append(f"| {a[0]['A']} / {a[0]['B']} | {a[0]['id']} / {a[1]['id']} | AB | "
                     f"{a[0]['generated'][0]}{a[1]['generated'][0]} | {b[0]['generated'][0]}{b[1]['generated'][0]} | "
                     f"{b[0]['gray'][0]}{b[1]['gray'][0]} |")
    lines += ["","两种模型在这 4 对题的原图上均能随图改选。不同真实场景还会改变背景、大小和视角，不能把结果解释为只依赖深度。","",
             "表 4　用两次推理合并出一个答案的正确数。NYU 先把换序分数反号，BLINK 保持图中标记含义不变，再取平均。"
             "平局沿用原序选择。这是双次推理的单答案指标，与表 2 的两次均正确不同。","",
             "| 数据 | 题数 | 基座 λ=0 | 基座 λ=1 | 512 步 λ=0 | 512 步 λ=1 |","|---|---:|---:|---:|---:|---:|"]
    for g,v in s.items():
        lines.append(f"| {GROUPS[g]} | {v['n']} | "+" | ".join(str(v[a][m]["pooled"]) for a in ARMS for m in ("zero","full"))+" |")
    lines += ["","## Phase 8.9　选项偏好何时改变","",
              "表 5　同一条训练轨迹。BLINK 共 124 题，按实际生成计分。仅回看过程，不用 BLINK 选检查点。","",
              "| 步数 | 训练七题双对 | BLINK 原序 / 换序正确 | 双对 | 换序不一致 | 原图选 A 原序 / 换序 | 灰图选 A 原序 / 换序 | 括号开头原序 / 换序 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,v in trace.items():
        lines.append(f"| {arm} | {v['focus']} | {v['orig']['correct']} / {v['swap']['correct']} | {v['both']} | {v['unstable']} | "
                    +" | ".join(f"{v['orig'][k]} / {v['swap'][k]}" for k in ("rgb_A","gray_A","format"))+" |")
    lines += ["","原顺序灰图在第 128 步已全选 B，此时训练七题只有一题双序都对。第 256 到 512 步之间，"
              "BLINK 换序不一致从 12 题增加到 32 题，原顺序括号开头从 35 次增加到 123 次。检查点只能定位变化区间，无法证明因果关系。","",
              "## Phase 8.10　把别的题的灰图分数拿来扣，会怎样？","",
              "在看过前述结果后增加的探索性检查。固定 λ=1，比较用本题灰图、同组同排列的灰图分数均值、随机换成其他题的灰图分数。"
              "随机对照固定种子 8810，每轮两种顺序一起换，排除题目分配给自身的情况。","",
              "表 6　双序正确数，均值与区间描述 2,000 次打乱的分布，区间不是模型泛化的置信区间。","",
              "| 数据 | 模型 | 本题灰图 | 组平均 | 打乱均值 | 打乱中间 95% | 打乱不低于本题的次数 |","|---|---|---:|---:|---:|---:|---:|"]
    for g,v in controls.items():
        for arm,x in v.items():
            lines.append(f"| {GROUPS[g]} | {arm} | {x['matched']} | {x['global_count']} | {x['shuffle_mean']:.2f} | "
                         f"{x['interval'][0]}–{x['interval'][1]} | {x['at_least_matched']} |")
    lines += ["","BLINK 同一排列的文字相同，等尺寸灰图只可能因原图尺寸等预处理信息而不同。"
              "NYU 的灰图额外保留物体名称。组平均使用整组无标签输入，属于离线诊断。"
              "新场景中，512 步模型本题校正达到 57 题，2,000 次打乱只有 46 次达到或超过这个数。"
              "但开发集上方向相反，且对比打乱的优势不等于相对未校正的显著提升。","",
              "## 结论边界","",
              "目前没有证据支持统一启用灰图校正。开发集选择了原分数，完全扣除在新场景上有局部收益，但与开发集方向相反。"
              "七题训练使用标签筛题，只有一个训练种子。本次只评估现有权重和推理决策，未证明门控训练提高了准确率。"]
    return "\n".join(lines)+"\n"


def format_check(data):
    """Keep only rows whose two formats, orders and arms all give a unique argmax."""
    formats = {"bare":("32","33"),"bracket":("4346","5349")}
    values = {}
    for t in csv_rows(INPUT/"tokens.csv"):
        if t["group"]=="blink":
            for fmt,(a,b) in formats.items():
                values[t["arm"],fmt,t["id"],t["order"]] = float(t["rgb_"+a])-float(t["rgb_"+b])
    ids = {i for _,_,i,_ in values}
    common = sorted(ids-{i for (_,_,i,_),v in values.items() if abs(v)<=EPS})
    require(len(ids)==124 and common,"No matched images")
    result = []
    for fmt in formats:
        for arm in ARMS:
            sets = []
            for o in ORDERS:
                sets.append({i for i in common if ("A" if values[arm,fmt,i,o]>0 else "B")
                             ==data[arm,"blink",i,o]["gold"]})
            result.append(dict(format=fmt,arm=arm,n=len(common),orig=len(sets[0]),swap=len(sets[1]),
                          both=len(sets[0]&sets[1]),unstable=len(sets[0]^sets[1])))
    return result


def finalize(lock,s,t,trace,controls,formats):
    raw = report(lock,s,t,trace,controls)
    rows = ["## Phase 8.11　回答格式会影响比较吗？","",
            "表 7　BLINK 两种首位格式分别比较 A/B，只使用两个模型、两种格式、两个顺序都无分数平局的共同题目。","",
            "| 首位格式 | 模型 | 共同题数 | 原序正确 | 换序正确 | 双序都对 | 换序不一致 |","|---|---|---:|---:|---:|---:|---:|"]
    for x in formats:
        rows.append("| "+" | ".join(map(str,x.values()))+" |")
    rows += ["","bare 只比较 A 与 B，bracket 只比较 (A 与 (B。这里对已有首位分数做条件比较，未要求模型重新按指定格式生成。"
             "低概率开头也会参与此诊断，且去平局会改变样本构成。两种格式下都能看到单序正确数提高，"
             "但换序不一致的增加在括号开头时更明显。格式变化不能单独解释全部结果。",""]
    return raw.replace("## 结论边界","\n".join(rows)+"\n## 结论边界")


def build():
    lock = verify()
    data = enrich(load(INPUT),lock)
    summary,table = analyze(data,lock)
    trace = trajectory(data)
    controls = {g:{a:placebo(data,g,a) for a in ARMS} for g in ("dev","new","blink")}
    for g,v in controls.items():
        for a,c in v.items():
            require(c["matched"]==summary[g][a]["full"]["both"],"Placebo alignment mismatch")
    fmt = format_check(data)
    results = dict(calibration=summary,trajectory=trace,controls=controls,formats=fmt)
    traj = [dict(arm=k,focus=r["focus"],both=r["both"],unstable=r["unstable"],
                 **{o+"_"+p:x for o in ORDERS for p,x in r[o].items()}) for k,r in trace.items()]
    view = (LAB/"phase87_view.html").read_text(encoding="utf-8")
    zero = {(r["group"],r["id"],r["arm"]):r["rescored"] for r in table if r["rule"]=="zero"}
    fields = ("group","id","pair","arm","A","B","gold","swap_gold","generated","gray","rescored","both")
    rows = [{**{k:r[k] for k in fields},"zero":zero[r["group"],r["id"],r["arm"]]} for r in table if r["rule"]=="full"]
    payload = dict(summary=summary,curve=traj,rows=rows)
    return {"report.md":finalize(lock,summary,table,trace,controls,fmt),
            "summary.json":json.dumps(results,ensure_ascii=False,indent=2)+"\n",
            "decisions.csv":csv_text(table),"trajectory.csv":csv_text(traj),
            "index.html":view.replace("@@DATA@@",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))}


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    check = ap.parse_args().check
    for file,content in build().items():
        path = OUT/file
        if check:
            require(path.read_bytes()==content.encode("utf-8"),"Out of date "+file)
        else:
            path.write_bytes(content.encode("utf-8"))
    print("Verified 8.7-8.11: dev lock, 72 fresh scenes, 5 BLINK checkpoints, gray and format controls")
