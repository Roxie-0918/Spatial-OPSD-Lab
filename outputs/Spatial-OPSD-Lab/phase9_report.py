"""Rebuild all Phase 9 tables without data files, torch, internet or images."""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from phase86_report import csv_rows, compare
from phase87_lock import LAB, read, sha, require
from phase87_report import csv_text

R = LAB/"runs"
OUT = R/"phase9-results"
TRAIN = R/"phase9-route-01"
ARMS = ("base","step512")
LABEL = {"count":"图片计数","locate":"按行列读数字","route":"按两步指令读数字","readrow":"整行转写",
         "crop":"目标格单独识别","name":"框内物体命名","center":"中心点坐标","x":"水平位置"}
ALIAS = {"man":"person","woman":"person","child":"person","boy":"person","girl":"person",
         "cellphone":"cell phone","mobile phone":"cell phone","phone":"cell phone","television":"tv",
         "sofa":"couch","bike":"bicycle","table":"dining table","fridge":"refrigerator"}
SIZES = {"count":491,"grid":320,"coco":159,"horizontal":106}


def coords(raw):
    # Do not silently recover truncated boxes.
    if not re.fullmatch(r"\(\s*\d{1,4}(?:\s*,\s*\d{1,4}){1,3}\s*\)",raw):
        return None,"invalid"
    p = [int(s) for s in re.findall(r"\d+",raw)]
    if max(p)>1000:
        return None,"invalid"
    if len(p)==2:
        return p,"point"
    if len(p)==4 and p[0]<p[2] and p[1]<p[3]:
        return [(p[0]+p[2])/2,(p[1]+p[3])/2],"box"
    return None,"invalid"


def assess(task,raw,gold):
    """Strict, diagnostic, valid syntax, parsed value. All invalid outputs stay in the denominator."""
    if task=="center":
        xy,fmt = coords(raw)
        hit = xy is not None and max(abs(q-float(t)) for q,t in zip(xy,gold.split(",")))<=100
        return hit and fmt=="point",hit,fmt=="point",xy
    if task=="name":
        s = raw.strip().lower().rstrip(".")
        return s==gold,ALIAS.get(s,s)==gold,bool(s),s
    if task=="readrow":
        return raw==gold,raw==gold,bool(re.fullmatch("[0-9]{3}",raw)),raw
    valid = bool(re.fullmatch(r"[0-9]{1,4}",raw))
    if task=="x":
        valid = valid and int(raw)<=1000
        correct = valid and abs(int(raw)-int(gold))<=100
    elif task=="count":
        correct = valid and int(raw)==int(gold)
    else:
        valid = valid and len(raw)==1
        correct = valid and raw==gold
    return correct,correct,valid,int(raw) if valid else None


def inputs():
    data,protocols = {},{}
    for ds,n in SIZES.items():
        path = R/f"phase9-{ds}-01"
        cfg,verified = read(path/"protocol.json"),read(path/"verified.json")
        require(cfg["dataset"]==ds and cfg["n"]==n and cfg["adapter"]==read(R/"phase86-01/verified.json")["step512"]
                and cfg["script_sha256"]==sha(LAB/"phase9_infer.py")
                and verified["protocol"]==sha(path/"protocol.json") and verified["scores"]==sha(path/"scores.csv"),ds)
        protocols[ds] = verified
        rows = csv_rows(path/"scores.csv")
        require(len(rows)==2*n,ds)
        for r in rows:
            key = r["arm"],r["id"]
            require(r["arm"] in ARMS and key not in data and r["task"] in LABEL,key)
            data[key] = r
    for (a,i),r in data.items():
        require(all(r[k]==data["base",i][k] for k in r if k not in ("arm","rgb","gray")),i)
        if r["task"]=="x":
            orig = data[a,i[:-2]]
            require(orig["image_sha256"]==r["image_sha256"] and r["gold"]==orig["gold"].split(",")[0],i)
    return data,protocols


def summarize(data):
    result,details = {},[]
    for task in LABEL:
        group = result[task] = {}
        for a in ARMS:
            rows = [r for (arm,_),r in data.items() if arm==a and r["task"]==task]
            good,relaxed,clean,gray,gaps,errs = set(),set(),set(),set(),[],[]
            paired = defaultdict(list)
            for r in rows:
                i = r["id"]
                ok,extra,valid,val = assess(task,r["rgb"],r["gold"])
                g = assess(task,r["gray"],r["gold"])[0]
                for flag,collection in ((ok,good),(extra,relaxed),(valid,clean),(g,gray)):
                    if flag: collection.add(i)
                if task in ("x","count") and valid:
                    errs.append(abs(val-int(r["gold"])))
                if r["pair"]:
                    paired[r["pair"]].append((r,val))
                details.append(dict(**r,correct=int(ok),diagnostic=int(extra),gray_match=int(g),valid=int(valid)))
            stats = group[a] = dict(n=len(rows),correct=len(good),diagnostic=len(relaxed),valid=len(clean),gray=len(gray))
            if errs:
                stats["mae_valid"] = round(mean(errs),4)
            if a=="base":
                old = good
            else:
                group["change"] = compare(old,good)
            if task=="count":
                stats["unique_images"] = len({r["image_sha256"] for r in rows})
                distinct = {(r["image_sha256"],r["prompt"]):r for r in rows}
                stats["unique_questions"] = len(distinct)
                stats["dedup_hits"] = sum(r["id"] in good for r in distinct.values())
                stats["gray_zero"] = sum(r["gray"]=="0" for r in rows)
                stats["per_target"] = {str(q):[sum(r["id"] in good for r in rows if int(r["gold"])==q),
                                                  sum(int(r["gold"])==q for r in rows)] for q in range(2,11)}
            if paired:
                both,diag = set(),set()
                for pair,items in paired.items():
                    (x,v),(y,w) = items
                    require(x["prompt"]==y["prompt"] and x["gold"]!=y["gold"] and x["image_sha256"]!=y["image_sha256"],pair)
                    if all(r["id"] in good for r,_ in items): both.add(pair)
                    if all(r["id"] in relaxed for r,_ in items): diag.add(pair)
                    if task in ("center","x"):
                        require(sum(int(r["gold"].split(",")[0]) for r,_ in items)==1000,pair)
                        if v is not None and w is not None:
                            u,z = (v[0],w[0]) if task=="center" else (v,w)
                            gaps.append(abs(u+z-1000))
                stats.update(pairs=len(paired),both=len(both),diag_both=len(diag))
                if gaps:
                    stats.update(mirror_error=round(mean(gaps),3),mirror_valid=len(gaps))
                if a=="base":
                    old_both = both
                else:
                    group["pair_change"] = compare(old_both,both)
    return result,details


def verify_data_source(digest):
    current=LAB/"phase9_data.py"
    if sha(current)==digest:
        return
    # Preserve inline study notes. The archived original must still match
    # byte-for-byte; allow only comments and non-semantic whitespace edits.
    import ast
    import tokenize
    name="phase98_data.py.txt" if digest=="685ca525144fad370c8e05dbca4ab911c13d0b248055c5a925c9f55956012a3a" else "phase9_data.py.txt"
    snapshot=LAB/"snapshots"/name
    require(snapshot.exists() and sha(snapshot)==digest,"Original data source missing or changed")
    def code(path):
        with path.open("rb") as f:
            tokens=[(t.type,t.string) for t in tokenize.tokenize(f.readline)
                    if t.type not in (tokenize.COMMENT,tokenize.NL,tokenize.NEWLINE)]
        return tokens,ast.dump(ast.parse(path.read_bytes()))
    require(code(current)==code(snapshot),"Data source logic changed")


def audit_training(directory=TRAIN):
    TRAIN = directory
    plan,meta,train,split = [read(TRAIN/f"{x}.json") for x in ("plan","verified","train","split")]
    original = read(R/"phase9-route-01/plan.json")
    require(plan==dict(original,seed=plan["seed"],initial=plan["initial"]), "Conditions changed across seeds")
    steps = read(TRAIN/"steps.json")
    for p,expected in (("plan.json",meta["plan"]),("train.json",meta["train"]),("steps.json",train["steps"]),
                       ("split.json",plan["split"]),("scores.csv",meta["scores"])):
        require(sha(TRAIN/p)==expected,p)
    require(plan["steps"]==len(steps)==120 and train["drift"]<=1e-6 and train["weights"]!=plan["initial"],"No update")
    require(plan["script"]==sha(LAB/"phase9_route.py"),"Source drift")
    verify_data_source(plan["source"])
    glyphs = [set(split["glyphs"][k]) for k in ("train","eval","pilot")]
    require([len(x) for x in glyphs]==[1080,720,360] and len(set.union(*glyphs))==2160,"Overlap")
    require(len({r["image_sha256"] for s in ("train","eval") for r in split[s]})==400,"Repeated boards")
    training = {r["id"]:r for r in split["train"]}
    require(len(training)==240 and all("gold" not in r for r in training.values()),"Label leakage")
    seen = set()
    for j,step in enumerate(steps,1):
        require(step["step"]==j and math.isfinite(step["loss"]) and step["loss"]>=-1e-5 and
                math.isfinite(step["grad_norm"]) and step["grad_norm"]>0,j)
        a,b = step["rollouts"]
        require(training[a["id"]]["pair"]==training[b["id"]]["pair"],"Mispaired update")
        seen.update([a["id"],b["id"]])
    require(seen==set(training),"Incomplete schedule")
    for r in split["train"]+split["eval"]:
        moves = re.findall(r"cell (up|left|right|down)\b",r["route"])
        require(len(moves)==2 and len(set(moves)&{"up","down"})==1,r["id"])
        row = 1 if "up" in moves else 3
        col = 1 if "left" in moves else 3
        require(f"row {row}, column {col} " in r["locate"],"Coordinate transform")
    gold = {r["id"]:r for r in split["eval"]}
    rows = {}
    for r in csv_rows(TRAIN/"scores.csv"):
        key = arm,task,i = r["arm"],r["task"],r["id"]
        require(key not in rows and arm in ("base","new_lora") and task in ("route","locate","wording") and
                r["gold"]==gold[i]["gold"] and r["pair"]==gold[i]["pair"],key)
        rows[key] = r
    require(len(rows)==960 and len(gold)==160,"Missing routes")
    pairs = defaultdict(list)
    for i,r in gold.items():
        pairs[r["pair"]].append(i)
    require(len(pairs)==80 and Counter(r["gold"] for r in gold.values())=={str(i):16 for i in range(10)},"Balance")
    for p,(i,j) in pairs.items():
        require(gold[i]["gold"]!=gold[j]["gold"] and all(gold[i][k]==gold[j][k] for k in ("route","wording","locate")),p)
    summary,details = {},[]
    for task in ("route","wording","locate"):
        stats = summary[task] = {}
        for arm in ("base","new_lora"):
            pred = {i:rows[arm,task,i]["rgb"] for i in gold}
            good = {i for i in gold if pred[i]==gold[i]["gold"]}
            both = {p for p,ids in pairs.items() if good.issuperset(ids)}
            stats[arm] = dict(n=160,correct=len(good),both=len(both),
                 gray=sum(rows[arm,task,i]["gray"]==gold[i]["gold"] for i in gold),
                 changed=sum(pred[i]!=pred[j] for i,j in pairs.values()),
                 invalid=sum(not bool(re.fullmatch("[0-9]",v)) for v in pred.values()))
            if arm=="base":
                old = both
            else:
                stats["pair_change"] = compare(old,both)
        for i,r in gold.items():
            details.append(dict(task=task,id=i,pair=r["pair"],prompt=r[task],gold=r["gold"],
                    base=rows["base",task,i]["rgb"],trained=rows["new_lora",task,i]["rgb"],
                    base_gray=rows["base",task,i]["gray"],trained_gray=rows["new_lora",task,i]["gray"]))
    return summary,details


SEEDS = ("913","916","917")
DIR = {"up":"上","down":"下","left":"左","right":"右"}


def directions(q):
    moves = re.findall(r"cell (up|down|left|right)\b",q)
    require(len(moves)==2 and len(set(moves)&{"up","down"})==1,"Direction pair")
    return "→".join(DIR[m] for m in moves)


def target(path):
    return (0 if "上" in path else 6)+(0 if "左" in path else 2)


def trials():
    metrics,records = {},{}
    checks = {}
    for seed in SEEDS:
        directory = TRAIN if seed=="913" else R/("phase9-route-"+seed)
        require(str(read(directory/"plan.json")["seed"])==seed,seed)
        metrics[seed],records[seed] = audit_training(directory)
        checks[seed] = read(directory/"verified.json")
        require([(x["id"],x["task"],x["base"],x["base_gray"]) for x in records[seed]]==
                [(x["id"],x["task"],x["base"],x["base_gray"]) for x in records["913"]],"Inconsistent base predictions")
    return metrics,records,checks


def alignment(records):
    require(sha(OUT/"order.csv")== (OUT/"order.sha256").read_text().strip(),"Order file differs")
    other = {(r["model"],r["id"]):r for r in csv_rows(OUT/"order.csv")}
    require(len(other)==640,"Incomplete order test")
    labels = {r["id"]:r for r in csv_rows(OUT/"positions.csv")}
    metadata = {r["id"]:r for r in read(TRAIN/"split.json")["eval"]}
    require(labels.keys()==metadata.keys(),"Board IDs")
    rows,stats = [],{}
    for model in ("base",*SEEDS):
        count = Counter()
        paths = defaultdict(Counter)
        for r in records["913" if model=="base" else model]:
            if r["task"]!="route":
                continue
            i = r["id"]
            first = r["base" if model=="base" else "trained"]
            second = other[model,i]["response"]
            order = directions(r["prompt"])
            alt = directions(other[model,i]["reversed_prompt"])
            grid = labels[i]["grid"]
            require(order[::-1]==alt and len(set(grid))==9 and len(grid)==9 and grid[target(order)]==r["gold"] and
                    labels[i]["image_sha256"]==metadata[i]["image_sha256"],i)
            pos = grid.index(first) if first in grid and len(first)==1 else -1
            pair_ok = first==second==r["gold"]
            valid = all(re.fullmatch("[0-9]",a) for a in (first,second))
            count.update(dict(n=1,orig=first==r["gold"],reverse=second==r["gold"],both=pair_ok,
                              different=first!=second,invalid=not valid))
            paths[order].update(dict(n=1,orig=first==r["gold"],reverse=second==r["gold"],both=pair_ok,
                                     top_left=pos==0))
            rows.append(dict(model=model,id=i,pair=r["pair"],grid=grid,path=order,gold=r["gold"],
                             original=first,reversed=second,pos=pos,destination=target(order),both=int(pair_ok)))
        require(len(paths)==8 and all(v["n"]==20 for v in paths.values()),model)
        stats[model] = dict(count,paths=dict(paths))
    return stats,rows


def markdown(probes,checks,runs,order):
    lines = ["# Phase 9　取消候选项后，学生能按方向找对格子吗？","",
             "[互动复查](index.html) · [全部任务预测](predictions.csv) · [路径换序](paired.csv) · [三次训练的逐题回答](routes.csv)","",
             "## 1　先用独立数据找错误来源","",
             "表 1　固定 Qwen3-VL-2B-Instruct 基座与上一阶段 NYU 七题 LoRA。每格为严格答对数，灰图列只统计与原题标签相同的次数。","",
             "| 任务 | 数量 | 基座 | 旧 LoRA | 基座灰图 | 旧 LoRA 灰图 |","|---|---:|---:|---:|---:|---:|"]
    for task,v in probes.items():
        a,b = (v[x] for x in ARMS)
        lines.append(f"| {LABEL[task]} | {a['n']} | {a['correct']} | {b['correct']} | {a['gray']} | {b['gray']} |")
    lines += ["","- [CountBenchQA](https://huggingface.co/datasets/vikhyatk/CountBenchQA) 使用 test 全部 491 行，只提供问题和图片。"
              "按图像字节与问题去重后为 488 题，基座和旧 LoRA 分别答对 405 和 404 题。灰图常回答 0，原题答案为 2–10。"
              "计数需要数字完全匹配，不把 0 等同于拒答。",
              "- [MNIST](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py) 使用测试划分构造 40 对网格，每对只交换目标格和另一行的一格。"
              "读行保留前导零。目标格裁剪额外给出了位置。按行列 78/80、方向 25/80 的差距促成后面的实验。"
              "四个任务重复使用相同图片，不能相加当作独立样本。",
              "- [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 采用 [Ultralytics 数据包](https://www.kaggle.com/datasets/ultralytics/coco128)。"
              "按唯一类别、面积、边长和偏离中线的条件筛出 53 张，每张取最大合格对象。原图和水平镜像共 106 个定位问题，另用 53 张原图的标注框询问物体名称。"
              "词名严格匹配只忽略大小写和末尾句点。事后加入同义词和上位词映射后分别为 47、46 题，仅作诊断。","",
              "中心点要求完整的 (x, y)，归一到 0–1000，两轴误差均不超过 100。只有 16 和 14 条满足两数格式。"
              "把完整四数框转成中心点后，分别有 72、76 次命中，镜像前后都命中 29、30 对。截断的输出计错。"
              "水平单值测试是后加的提示对照，误差门槛相同，原图和镜像都命中只有 0、1 对。","",
              "外部任务批量为 4，中心点与命名混合批的首 4 条逐条复跑时，基座有 3 条原文一致、旧 LoRA 有 1 条一致。"
              "部分坐标对批处理数值变化敏感，不解释微小差异。其他三个批次的首批检查均为 4/4。"
              "以上是本项目的自由回答协议，非原始数据集官方分数。","",
              "## 2　用行列提示教会学生执行路径","",
              "学生看到原图和两步方向，例如从中心先右再上。冻结的同一基座教师看到同一张图和由路径计算的第 1 行第 3 列。"
              "教师没有看到目标数字标签。学生在线贪心生成，沿学生回答逐 token 计算全词表反向 KL，排除 EOS。"
              "数字标签用于生成网格、平衡和评分。行列由程序直接算出，所以也要和直接改写为行列的问题比较。","",
              "从原始基座新建 LoRA，未接续旧权重。末 8 层 q/v 投影，秩 8，α=16，AdamW，学习率 0.0001，梯度裁剪 1。"
              "每步一对图，共 120 步。每轮只评估最终权重。训练、测试和预实验分别使用 1080、720、360 个像素哈希互斥的手写字形。"
              "训练来自 MNIST train，测试和预实验来自 test。80 对新测试图的答案均衡，单个数字各出现 16 次。","",
              "表 2　主指标为每对交换目标的图片都答对。三个训练种子只改变 LoRA 初始化和样本顺序，使用相同数据。","",
              "| 模型 | 两步正确 / 160 | 配对都对 / 80 | 新增 / 失去 | 灰图命中 / 160 | 改写正确 / 160 | 改写无效输出 | 直接行列 / 160 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("base",*SEEDS):
        v = runs["913" if k=="base" else k]
        a,b,c = (v[m]["base" if k=="base" else "new_lora"] for m in ("route","wording","locate"))
        change = v["route"]["pair_change"]
        delta = "—" if k=="base" else f"+{len(change['gained'])} / −{len(change['lost'])}"
        lines.append(f"| {k} | {a['correct']} | {a['both']} | {delta} | {a['gray']} | {b['correct']} | {b['invalid']} | {c['correct']} |")
    lines += ["","改写指令保留相同步骤，每条最多 6 个生成 token。多余解释、未完成回答或非单个数字均计错。"
              "改写得分同时受格式遵循影响。灰图不具备有效目标，匹配次数不能当作视觉能力分数。","",
              "## 3　位置与顺序复查","",
              "不换图，把两步垂直和水平方向对调。两条路径的终点保持不变。每个原方向组合含 20 张图，来自 10 对。"
              "这一步在看到首轮错误后追加，只作诊断。通过把输出数字与九个互异格子的字形标签匹配，可定位答案对应哪个格子，不能视作注意力可视化。","",
              "表 3　同一张图，两种说法都正确的图片数及总改答数。","",
              "| 模型 | 原路径 / 160 | 换序 / 160 | 两种都对 / 160 | 改答 / 160 | 右→上 / 20 | 这 20 题输出左上格数字 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for k,v in order.items():
        path = v["paths"]["右→上"]
        lines.append(f"| {k} | {v['orig']} | {v['reverse']} | {v['both']} | {v['different']} | {path['orig']} | {path['top_left']} |")
    lines += ["","## 4　怎么使用这些结果","",
              "能把自然语言路径精确转成坐标时，程序改写加基座识别是很强的低成本对照，达到 159/160。"
              "这里的学习目标是让学生无需额外坐标也能执行指令。路径训练和测试使用同样八种移动模板、同样 3×3 尺寸和四个角点。"
              "还不能推断任意路径、多尺寸网格或真实场景上的训练收益。前表 1 测的是旧 LoRA，不用于评价这三个新权重。","",
              f"本机训练与评估峰值显存分配最高 {max(v['peak_gib'] for v in checks.values()):.2f} GiB（PyTorch 统计）。"
              "复核时逐项检查字形不重叠、每步输入、梯度、跨轮基座输出一致性、灰图对照、权重与日志摘要。"]
    return "\n".join(lines)+"\n"


def retention(data):
    path = OUT/"retention.csv"
    require(sha(path)==(OUT/"retention.sha256").read_text().strip(),"Retention log changed")
    old = {i:r for (arm,i),r in data.items() if arm=="base" and r["task"]=="count"}
    entries = csv_rows(path)
    require(len(entries)==len(SEEDS)*len(old),"Missing count rows")
    good = {i for i,r in old.items() if assess("count",r["rgb"],r["gold"])[0]}
    results = {}
    for k in SEEDS:
        d = TRAIN if k=="913" else R/("phase9-route-"+k)
        digest = read(d/"train.json")["weights"]
        run = {r["id"]:r for r in entries if r["seed"]==k}
        require(run.keys()==old.keys() and all(r["weights"]==digest for r in run.values()),k)
        scores = {i:assess("count",r["raw"],old[i]["gold"]) for i,r in run.items()}
        correct = {i for i,v in scores.items() if v[0]}
        results[k] = dict(n=len(run),correct=len(correct),invalid=sum(not v[2] for v in scores.values()),
                          changed=sum(r["raw"]!=old[i]["rgb"] for i,r in run.items()),change=compare(good,correct))
    return results


def build():
    data,protos = inputs()
    probes,details = summarize(data)
    runs,records,checks = trials()
    order,rows = alignment(records)
    for seed in SEEDS:
        require(order[seed]["orig"]==runs[seed]["route"]["new_lora"]["correct"],seed)
    report = markdown(probes,checks,runs,order)
    counts = retention(data)
    lines = ["## 4　网格训练后还会数真实图片里的物体吗？","",
             "表 4　使用与最初完全相同的 491 条 CountBenchQA 问题、图片和生成设置。基座原始回答正确 407 条。","",
             "| 种子 | 正确数 | 回答发生变化 | 改对 / 改错 | 格式无效 |","|---|---:|---:|---:|---:|"]
    for seed,v in counts.items():
        c = v["change"]
        lines.append(f"| {seed} | {v['correct']} | {v['changed']} | +{len(c['gained'])} / −{len(c['lost'])} | {v['invalid']} |")
    lines += ["","这组回测只检查真实图片计数。单一数据源无法覆盖其他能力。[三次回测原文](retention.csv)","",
              "## 5　怎么使用这些结果"]
    report = report.replace("## 4　怎么使用这些结果","\n".join(lines))
    med = sorted(runs[k]["route"]["new_lora"]["both"] for k in SEEDS)[1]
    report = report.replace("## 1　先用独立数据找错误来源",
        f"在相同测试图上，基座有 21/80 对两图都答对，新 LoRA 三次训练的中位数是 {med}/80。"
        "这三个结果共享测试集，不能按 240 对独立图片计算。\n\n## 1　先用独立数据找错误来源")
    payload = dict(scores=runs,order=order,rows=rows,
                   external=[[LABEL[k],v["base"]["n"],v["base"]["correct"],v["step512"]["correct"],v["base"]["gray"]]
                             for k,v in probes.items()])
    view = (LAB/"phase9_view.html").read_text(encoding="utf-8")
    summary = dict(probes=probes,training=runs,reversed_order=order,retention=counts,training_metadata=checks,checks=protos)
    payload["retention"] = counts
    return {"report.md":report,"summary.json":json.dumps(summary,ensure_ascii=False,indent=2)+"\n",
            "predictions.csv":csv_text(details),"paired.csv":csv_text(rows),
            "routes.csv":csv_text([dict(seed=k,**r) for k in SEEDS for r in records[k]]),
            "index.html":view.replace("@@DATA@@",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    for filename,text in build().items():
        path = OUT/filename
        if check:
            require(path.read_bytes()==text.encode("utf-8"),"Stale output "+filename)
        else:
            path.write_bytes(text.encode("utf-8"))
    print("Phase 9 checks passed: 1076 pilot prompts, 3 training seeds, disjoint glyphs and order tests")
