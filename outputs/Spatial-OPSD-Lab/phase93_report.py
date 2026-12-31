"""Offline, paired within seed. The statistical resampling unit is an entire image pair."""
import argparse
import json
import math
import random
from collections import Counter,defaultdict
from statistics import mean
from phase9_report import (R, LAB, TRAIN, SEEDS, audit_training, directions, target,
                           csv_rows, csv_text, sha, read, require)

M = R/"phase92-01"
D = R/"phase93-01"
ARMS = {"base":"未训练基座","original":"同对同序","mixed":"同对异序","dual":"每图双序"}


def reference(seed):
    return TRAIN if seed=="913" else R/f"phase9-route-{seed}"


def inputs(root):
    cfg,split = read(root/"protocol.json"),read(root/"split.json")
    script = "phase92_train.py" if root==M else "phase93_train.py"
    require(sha(root/"split.json")==cfg["split"] and cfg["source"]==sha(TRAIN/"split.json")
            and cfg["script"]==sha(LAB/script) and cfg["seeds"]==list(SEEDS),script)
    if root==D:
        require(cfg["mixed"]==sha(M/"split.json"),"Incorrect reference")
    return split


def check_splits():
    old = read(TRAIN/"split.json")
    mixed,dual = inputs(M),inputs(D)
    hashes = [set(old["glyphs"][k]) for k in ("train","eval","pilot")]
    hashes.extend([set(mixed["new_glyphs"]),set(dual["glyphs"])])
    require(len(set.union(*hashes))==sum(map(len,hashes))==3240,"Glyph reuse")
    require(len(mixed["train"])==240 and len(mixed["test"])==240 and len(dual["test"])==160,"Split sizes")
    for j,(orig,new) in enumerate(zip(old["train"],mixed["train"],strict=True)):
        require("gold" not in orig and "gold" not in new,"Unexpected supervision")
        require(all(orig[k]==new[k] for k in ("id","pair","locate","image_sha256")),j)
        order = directions(orig["route"])
        require(directions(new["route"])==(order[::-1] if j%2 else order),j)
    require(Counter(x["route"] for x in old["train"])==Counter(x["route"] for x in mixed["train"]),"Changed path distribution")
    require([{k:v for k,v in r.items() if k!="group"} for r in mixed["test"] if r["group"]=="prior"]==old["eval"],"Prior drift")
    boards = old["train"]+mixed["test"]+dual["test"]
    require(len({r["image_sha256"] for r in boards})==len(boards),"Duplicate boards")
    return mixed,dual


def audit_run(root,seed):
    out = root/seed
    source = reference(seed)
    meta,result,match = [read(out/name) for name in ("verified.json","train.json","match.json")]
    require(sha(out/"scores.csv")==meta["scores"] and sha(out/"train.json")==meta["train"] and
            sha(out/"steps.json")==result["steps"] and result["drift"]<=1e-6,"Changed logs")
    require(match["protocol"]==sha(root/"protocol.json") and match["reference"]==sha(source/"plan.json")
            and match["initial"]==read(source/"plan.json")["initial"]!=result["weights"],seed)
    logs = read(out/"steps.json")
    require(len(logs)==120,seed)
    for j,(s,ref) in enumerate(zip(logs,read(source/"steps.json"),strict=True),1):
        ids = [r["id"] for r in ref["rollouts"]]
        if root==D:
            ids = [name for key in ids for name in (key,key+"-rev")]
        require(ids==[z["id"] for z in s["rollouts"]] and s["step"]==j,"Training schedule changed")
        require(math.isfinite(s["loss"]) and s["loss"]>=-1e-5 and 0<s["grad_norm"]<math.inf,j)
        require(sum(len(r["response_ids"]) for r in s["rollouts"])==s["tokens"],j)
    return dict(seconds=result["train_seconds"],peak=meta["peak_gib"],responses=sum(len(s["rollouts"]) for s in logs))


def read_data(root,items):
    rows = {}
    costs = {}
    for seed in SEEDS:
        costs[seed] = audit_run(root,seed)
        for r in csv_rows(root/seed/"scores.csv"):
            key = (seed,r["arm"],r["id"])
            require(key not in rows and (r["arm"]!="base" or seed=="913"),key)
            rows[key] = r
    expected = 80+3*(240+80) if root==M else 160+3*3*160
    require(len(rows)==expected,"Missing predictions")
    table = []
    for item in items["test"]:
        label = item["group"] if root==M else "final"
        a = directions(item["route"] if root==M else item["original"])
        if root==D:
            require(directions(item["reverse"])==a[::-1],"Incorrect reversal")
        for seed in SEEDS:
            for arm in ARMS:
                if arm=="base" and seed!="913" or root==M and arm=="dual":
                    continue
                if label=="prior" and arm!="mixed":
                    continue
                r = rows.pop((seed,arm,item["id"]))
                p,q = r["original"],r["reverse"]
                gold = item["gold"]
                table.append(dict(group=label,seed=seed,arm=arm,id=item["id"],pair=item["pair"],path=a,gold=gold,
                    first=p,reverse=q,both=int(p==gold==q),changed=int(p!=q),
                    wording=r.get("wording",""),gray=r.get("gray","")))
    require(not rows,"Extraneous predictions")
    return table,costs


def measure(rows):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["pair"]].append(r)
    for one,two in pairs.values():
        require(one["path"]==two["path"] and one["gold"]!=two["gold"],"Bad pair")
    paths = {}
    for key in sorted({r["path"] for r in rows}):
        # Count each order once for every image reaching this endpoint.
        seen = [(r["first"] if r["path"]==key else r["reverse"])==r["gold"]
                  for r in rows if r["path"] in (key,key[::-1])]
        paths[key] = dict(correct=sum(seen),n=len(seen))
    return dict(n=len(rows),both=sum(r["both"] for r in rows),changed=sum(r["changed"] for r in rows),
        horizontal=sum(r["first" if r["path"][0] in "左右" else "reverse"]==r["gold"] for r in rows),
        vertical=sum(r["first" if r["path"][0] in "上下" else "reverse"]==r["gold"] for r in rows),
        first=sum(r["first"]==r["gold"] for r in rows),reverse=sum(r["reverse"]==r["gold"] for r in rows),
        all4=sum(all(r["both"] for r in pair) for pair in pairs.values()),
        pairs=len(pairs),wording=sum(r["wording"]==r["gold"] for r in rows) if rows[0]["group"]=="final" else None,
        gray=sum(r["gray"]==r["gold"] for r in rows) if rows[0]["group"]=="final" else None,paths=paths)


def paired_interval(rows,ref,arm):
    delta = defaultdict(int)
    ids = {r["pair"] for r in rows}
    for r in rows:
        if r["arm"] in (ref,arm):
            delta[r["pair"]] += r["both"] * (1 if r["arm"]==arm else -1)
    require(set(delta)==ids,"Missing matched predictions")
    values = [delta[i]/(2*len(SEEDS))*100 for i in sorted(ids)]
    rng = random.Random(9393)
    boot = sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(5000))
    return dict(delta_pp=round(mean(values),2),low=round(boot[125],2),high=round(boot[4874],2))


def analyze():
    m,d = check_splits()
    for seed in SEEDS:
        audit_training(reference(seed))
    mixed,cm = read_data(M,m)
    final,cd = read_data(D,d)
    result = {}
    for group,data in (("fresh",mixed),("prior",mixed),("final",final)):
        rows = [r for r in data if r["group"]==group]
        groups = defaultdict(list)
        for r in rows:
            groups[r["seed"],r["arm"]].append(r)
        stats = [dict(arm=arm,seed=seed,**measure(sel)) for (seed,arm),sel in groups.items()]
        intervals = {}
        if group!="prior":
            intervals["mixed-original"] = paired_interval(rows,"original","mixed")
        if group=="final":
            intervals["dual-original"] = paired_interval(rows,"original","dual")
            intervals["dual-mixed"] = paired_interval(rows,"mixed","dual")
        result[group] = dict(scores=stats,intervals=intervals)
    result["cost"] = dict(original={s:read(reference(s)/"train.json")["train_seconds"] for s in SEEDS},mixed=cm,dual=cd)
    return result,mixed+final


def baseline(rows):
    checks = read(D/"reference.json")
    require(sha(D/"reference.csv")==checks["sha256"] and sha(LAB/"phase93_reference.py")==checks["script"],"Reference")
    reference_rows = {r["id"]:r for r in csv_rows(D/"reference.csv")}
    examples = {r["id"]:r for r in read(D/"split.json")["test"]}
    require(examples.keys()==reference_rows.keys() and len(examples)==160,"Incomplete reference")
    count = 0
    for key,row in examples.items():
        q = reference_rows[key]
        pos = target(directions(row["original"]))
        col,rownum = pos%3+1,pos//3+1
        require(q["image_sha256"]==row["image_sha256"] and q["grid"][pos]==row["gold"] and
                len(q["grid"])==len(set(q["grid"]))==9 and f"row {rownum}, column {col}" in row["locate"],key)
        count += int(q["answer"]==row["gold"])
    for r in rows:
        if r["group"]=="final":
            q = reference_rows[r["id"]]
            r.update(grid=q["grid"],coordinate=q["answer"])
        else:
            r.update(grid="",coordinate="")
    return count


def render(s):
    lines = ["# Phase 9.2–9.3　换个说法，学生还能走到同一格吗？","",
             "[交互对照](index.html) · [逐题记录](comparison.csv) · [各方向正确数](directions.csv) · [统计结果](summary.json)","",
             "从中心走一步水平、一步垂直，两步对调不会改变终点。例如，先右后上与先上后右都应该读右上角。"
             "每个格子的数字不同，输出不需要从给定选项中选择。","",
             "在最后一批 160 张图上，三个种子的双序都对比例均值分别为同对同序 48.75%、同对异序 51.04%、每图双序 52.92%。"
             "每图双序相对同对同序提高 4.17 个百分点，但每次更新处理了两倍的回答。与同对异序的差距较小，重采样区间包含零。","",
             "## 1　训练条件","",
             "每个种子从同一组初始 LoRA 参数出发，使用相同的 120 对训练图、批次顺序、学习率和 120 次更新。"
             "每对图中的两张图交换了目标位置和另一个位置的数字。教师看同一张图和路径换算出的行列提示，始终冻结。"
             "学生在线生成，再按学生的回答计算全词表反向 KL，不把目标数字送进损失。","",
             "表 1　三种训练方式。示例终点都是右上角，耗时为三个种子的训练阶段均值，不含评测。","",
             "| 训练方式 | 第一张图 | 第二张图 | 每步回答 | 每轮回答 | 平均秒数 |","|---|---|---|---:|---:|---:|"]
    cost = s["cost"]
    lines += [f"| 同对同序 | 右→上 | 右→上 | 2 | 240 | {mean(cost['original'].values()):.1f} |",
              f"| 同对异序 | 右→上 | 上→右 | 2 | 240 | {mean(v['seconds'] for v in cost['mixed'].values()):.1f} |",
              f"| 每图双序 | 两种 | 两种 | 4 | 480 | {mean(v['seconds'] for v in cost['dual'].values()):.1f} |","",
              "同对异序只修改每对中第二张图的路径说法，八种路径在训练集中的总频次不变。"
              "每图双序在同一次更新里让同一张图接受两种指令，对四条回答的 token 求平均，没有增加显式一致性损失。","",
              "## 2　全新网格的验证","",
              "先看主指标“双序都对”，即同一张图两种指令都答对。再看更严格的“四答全对”，即交换数字前后两张图的四个回答全对。"
              "单看改答数会把两次都错且答案相同的情况也视为稳定。原序和换序分别生成，两次不会互相看到答案。",""]
    for i,(group,n) in enumerate((("fresh",80),("final",160)),2):
        lines += [f"表 {i}　Phase 9.{i} 的独立测试，{n//2} 对图，{n} 张。","",
              f"| 训练方式 | 种子 | 原序 / {n} | 换序 / {n} | 双序都对 / {n} | 改答 / {n} | 四答全对 / {n//2} |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for r in s[group]["scores"]:
            seed = "—" if r["arm"]=="base" else r["seed"]
            lines.append(f"| {ARMS[r['arm']]} | {seed} | {r['first']} | {r['reverse']} | {r['both']} | {r['changed']} | {r['all4']} |")
        lines.append("")
        for name,iv in s[group]["intervals"].items():
            new,old = name.split("-")
            lines.append(f"- {ARMS[new]}相对{ARMS[old]}，双序都对比例的平均差为 {iv['delta_pp']:+.2f} 个百分点，"
                         f"配对重采样 95% 区间 [{iv['low']:+.2f}, {iv['high']:+.2f}]。")
        lines.append("")
    lines += ["两个阶段的新增网格不重叠。三次训练共享各阶段的题目。先对同一图对内的两张图和三个种子取平均差，"
              "再以整对图片为单位有放回抽样 5,000 次，取百分位数。区间描述样本差异，未涵盖重新抽取训练数据或模型的全部不确定性。"
              "此前已见的 160 张图只用于排查，存放在逐题记录的 prior 分组。","",
              "## 3　方向和措辞的影响","",
              "表 4　最后 160 张图，固定先水平或先垂直各作答一次。改写指令使用另一种英文句式。灰图仅统计和原题数字碰巧一致的次数。","",
              "| 训练方式 | 种子 | 水平优先 | 垂直优先 | 改写答对 | 灰图命中 | 右→上答对 / 40 | 上→右答对 / 40 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in s["final"]["scores"]:
        seed = "—" if r["arm"]=="base" else r["seed"]
        lines.append(f"| {ARMS[r['arm']]} | {seed} | {r['horizontal']} | {r['vertical']} | {r['wording']} | {r['gray']} | "
                     f"{r['paths']['右→上']['correct']} | {r['paths']['上→右']['correct']} |")
    lines += ["",f"这批图片上，先用规则换算行列、再让原始基座只读一次图，答对 **{s['coordinate']}/160**。"
              "该分数是单次识别准确率，不能直接与双序都对相比。行列可从文字精确推导，部署时能解析命令就可以采用这个对照方案。","",
              "## 4　如何解读","",
              "同对同序在三个种子上的双序正确数是 80、71、83，每图双序是 83、85、86。增量分别为 3、14、3，"
              "其中 14 张来自种子 916。更严格的四答全对率只从 41.67% 增至 43.33%，其中种子 917 还少了一对。"
              "按两个指令顺序逐图检查，先右后上仍是明显弱项。不能仅凭均值把两倍训练开销解释为稳定解决换序问题。","",
              "本轮的原训练对照维持每对图片相同的路径说法。若以控制成本为主，可保留同对异序作为候选，它的主指标仍需更多证据。"
              "每图双序同时改变了每步样本曝光量和指令配比，无法仅用这组实验隔离其中一个因素的作用。","",
              "## 5　适用范围","",
              "这里考察的是同一 3×3 布局下未见手写字形的迁移。八种移动模板在训练中均已出现。"
              "训练种子采用 913、916、917，每个种子只评估最后一个检查点，未按测试结果选模型。"
              "与最初的计数任务分开报告，本阶段没有在真实照片上重新测试新权重。"]
    return "\n".join(lines)+"\n"


def build():
    stats,rows = analyze()
    stats["coordinate"] = baseline(rows)
    directions_table = []
    for group in ("fresh","final"):
        for row in stats[group]["scores"]:
            for path,v in row["paths"].items():
                directions_table.append(dict(group=group,seed=row["seed"],arm=row["arm"],path=path,**v))
    payload = dict(names=ARMS,coordinate=stats["coordinate"],scores=stats["final"]["scores"],
                   rows=[r for r in rows if r["group"]=="final"])
    view = (LAB/"phase93_view.html").read_text(encoding="utf-8")
    return {"comparison.csv":csv_text(rows),"directions.csv":csv_text(directions_table),
            "report.md":render(stats),"summary.json":json.dumps(stats,indent=2,ensure_ascii=False)+"\n",
            "index.html":view.replace("@@DATA@@",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    for name,text in build().items():
        if args.check:
            require((D/name).read_bytes()==text.encode("utf-8"),"Stale "+name)
        else:
            (D/name).write_bytes(text.encode("utf-8"))
    print("Phase 9.2 and 9.3 verified. Matched initialization, training schedules, held-out glyphs and predictions.")
