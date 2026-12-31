"""Phase 8.6. Offline replay from the two inference passes, standard library only."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

GROUPS = {"blink":124, "nyu":16, "dev":32}
NAMES = {"blink":"BLINK", "nyu":"NYU 留出", "dev":"NYU 开发"}
ARMS = ("base","step512")
ORDERS = ("orig","swap")
STARTS = {"A":("32","4346"), "B":("33","5349")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def score(row, tokens, view):
    prefix = view+"_"
    c = row[prefix+"choice"]
    require(c in STARTS and row[prefix+"first"] in STARTS[c], "Unparsed or ambiguous response")
    raw = row[prefix+"raw"]
    allowed = (c, c+" is closer", f"({c}) {c} is closer") if row["group"]=="blink" else (c, c+". "+row[c])
    require(raw in allowed, "Contradictory response "+raw)
    lp = {j:float(tokens[prefix+j]) for pair in STARTS.values() for j in pair}
    require(all(math.isfinite(x) and x<=0 for x in lp.values()), "Bad log probability")
    require(all(abs(lp[ids[0]]-float(row[prefix+"logp_"+letter]))<1e-6
                for letter,ids in STARTS.items()), "Generation and rescore disagree")
    require(lp[row[prefix+"first"]]==max(lp.values()), "Greedy token mismatch")
    p = {letter:sum(math.exp(lp[j]) for j in pair) for letter,pair in STARTS.items()}
    mass = p["A"]+p["B"]
    require(0 < mass <= 1+1e-8 and min(p.values())>0, "Bad probability mass")
    return dict(choice=c, mass=mass, logp=math.log(p[row["gold"]]),
                margin=math.log(p["A"]/p["B"]), tie=list(lp.values()).count(max(lp.values()))>1)


def validate_pair(orig, swap):
    require(orig["A"]!=orig["B"] and orig["gold"] in STARTS and swap["gold"] in STARTS,
            "Invalid choices")
    a,b = orig["A"], orig["B"]
    expected = ("A","B") if orig["group"]=="blink" else (b,a)
    require((swap["A"],swap["B"])==expected and orig[orig["gold"]]==swap[swap["gold"]],
            "Order changed the target object")


def load(out):
    meta, verify, extra = [read(out/f) for f in ("protocol.json","verified.json","tokens_verified.json")]
    prior = out.parent/"phase85-01"
    require(meta["step512"]==verify["step512"]==read(prior/"eval/verified.json")["weights"]["step512"]
            ==read(prior/"step512/summary.json")["final_sha256"], "Wrong adapter")
    require(extra["ids"]=={"A":32,"B":33,"(A":4346,"(B":5349} and extra["blink_prompts"]==2,
            "Unexpected tokens or prompts")
    for file, digest in (("scores.csv",verify["scores_sha256"]),("tokens.csv",extra["sha256"])):
        require(hashlib.sha256((out/file).read_bytes()).hexdigest()==digest, file+" differs")
    data = {}
    for r,t in zip(csv_rows(out/"scores.csv"), csv_rows(out/"tokens.csv"), strict=True):
        fields = ("arm","group","id","order")
        key = tuple(r[k] for k in fields)
        require(key not in data and key==tuple(t[k] for k in fields), "Duplicate or misaligned row")
        require(r["group"] in GROUPS and r["arm"] in ARMS and r["order"] in ORDERS, key)
        for v in ("rgb","gray"):
            r[v] = score(r,t,v)
        r["delta"] = r["rgb"]["logp"]-r["gray"]["logp"]
        data[key] = r
    require(len(data)==verify["rows"]==extra["rows"]==meta["n"]*2==4*sum(GROUPS.values()),"Wrong size")
    for g,n in GROUPS.items():
        ids = {i for _,group,i,_ in data if group==g}
        require(len(ids)==n,g)
        for i in ids:
            for arm in ARMS:
                validate_pair(*(data[arm,g,i,o] for o in ORDERS))
            for o in ORDERS:
                for field in ("A","B","gold"):
                    require(data["base",g,i,o][field]==data["step512",g,i,o][field], "Changed metadata")
    seen = set()
    for r in csv_rows(out.parent/"phase68-01/external/scores.csv"):
        if r["arm"]=="base":
            key = ("base",r["group"].removesuffix("_ba"),r["id"],"swap" if r["group"]=="blink_ba" else "orig")
            a = data[key]
            require((a["gold"],a["rgb_raw"],a["rgb_choice"])==(r["gold"],r["raw"],r["choice"]),key)
            seen.add(key)
    require(len(seen)==264,"Missing historical baseline")
    for r in csv_rows(prior/"scores.csv"):
        if r["step"] in ("0","512") and r["group"]=="dev":
            key = ("base" if r["step"]=="0" else "step512","dev",r["id"],r["order"])
            a = data[key]
            require(a["rgb_raw"]==r["answer"] and a[a["gold"]]==r["gold"] and a[a["rgb_choice"]]==r["prediction"],key)
            seen.add(key)
    require(len(seen)==392,"Missing historical dev predictions")
    return data


def auc(rows, view):
    # Probability that a gold-A image ranks ahead of a gold-B image. Half credit for ties.
    pos,neg = [[r[view]["margin"] for r in rows if r["gold"]==c] for c in STARTS]
    return mean((x>y)+0.5*(x==y) for x in pos for y in neg)


def exact_p(gained,lost):
    n = gained+lost
    return min(1., 2*sum(math.comb(n,k) for k in range(min(gained,lost)+1))/2**n)


def compare(old,new):
    gained, lost = sorted(new-old), sorted(old-new)
    return dict(gained=gained, lost=lost, paired_p=exact_p(len(gained),len(lost)))


def analyze(data):
    result, pairs = {}, []
    for g,n in GROUPS.items():
        ids = sorted({i for _,group,i,_ in data if group==g})
        item = result[g] = {"n":n}
        for arm in ARMS:
            correct = {}
            stats = item[arm] = {}
            for o in ORDERS:
                rows = [data[arm,g,i,o] for i in ids]
                correct[o] = {r["id"] for r in rows if r["rgb_choice"]==r["gold"]}
                gray = sum(r["gray_choice"]==r["gold"] for r in rows)
                stats[o] = dict(correct=len(correct[o]), gray_match=gray, gap_pp=100*(len(correct[o])-gray)/n,
                    gold_A=sum(r["gold"]=="A" for r in rows), rgb_A=sum(r["rgb_choice"]=="A" for r in rows),
                    gray_A=sum(r["gray_choice"]=="A" for r in rows),
                    gray_flips=sum(r["rgb_choice"]!=r["gray_choice"] for r in rows),
                    delta=mean(r["delta"] for r in rows), min_mass=min(r[v]["mass"] for r in rows for v in ("rgb","gray")),
                    rgb_ties=sum(r["rgb"]["tie"] for r in rows), gray_ties=sum(r["gray"]["tie"] for r in rows))
                if g=="blink":
                    stats[o]["by_label"] = {c:sum(r["gold"]==r["rgb_choice"]==c for r in rows) for c in STARTS}
                    stats[o].update(rgb_auc=auc(rows,"rgb"),gray_auc=auc(rows,"gray"))
            correct["both"] = correct["orig"] & correct["swap"]
            stats.update(both=len(correct["both"]), inconsistent=len(correct["orig"] ^ correct["swap"]))
            if arm=="base":
                before = correct
            else:
                item["change"] = {k:compare(before[k],correct[k]) for k in correct}
        for i in ids:
            row = dict(group=g,id=i)
            for o in ORDERS:
                a,b = (data[arm,g,i,o] for arm in ARMS)
                row[o+"_gold"] = a["gold"]
                row[o+"_rgb"] = a["rgb_choice"]+"→"+b["rgb_choice"]
                row[o+"_gray"] = a["gray_choice"]+"→"+b["gray_choice"]
                row[o+"_delta_base"] = round(a["delta"],6)
                row[o+"_delta_512"] = round(b["delta"],6)
            row["target"] = a[a["gold"]]
            row["rgb_ties"] = ", ".join(arm+"/"+o for arm in ARMS for o in ORDERS if data[arm,g,i,o]["rgb"]["tie"])
            row["gray_ties"] = ", ".join(arm+"/"+o for arm in ARMS for o in ORDERS if data[arm,g,i,o]["gray"]["tie"])
            row["both"] = ("新增" if i in correct["both"]-before["both"] else "失去" if i in before["both"]-correct["both"]
                           else "保持双对" if i in correct["both"] else "均未双对")
            pairs.append(row)
        clean = {r["id"] for r in pairs if r["group"]==g and not r["rgb_ties"]}
        item["no_rgb_ties"] = dict(n=len(clean), base=len(clean & before["both"]), step512=len(clean & correct["both"]))
        for o in ORDERS:
            subset = [r for r in pairs if r["group"]==g]
            for move in ("A→B","B→A"):
                item["change"][o][move] = sum(r[o+"_rgb"]==move for r in subset)
            item["change"][o]["gray_same_move"] = sum(r[o+"_rgb"]==r[o+"_gray"] and r[o+"_rgb"] in ("A→B","B→A")
                                                     for r in subset)
    return result, pairs


def markdown(s, pairs):
    b = s["blink"]
    lines = ["# Phase 8.6　七道错题训练后，学生更会看图了吗？","",
             "固定 Qwen3-VL-2B-Instruct 和 Phase 8.5 第 512 步 LoRA，同一基座关闭与开启适配器各测一次。"
             "每题两种顺序，原图和等尺寸纯灰图分别贪心生成，最多 12 个 token。全程不输入深度。","",
             "## 1　原图生成结果","",
             "表 1　按题配对的正确数和换序不一致数。箭头左边为基座，右边为第 512 步。","",
             "| 数据 | 题数 | 原顺序 | 换序 | 双序都对 | 新增 / 失去双对 | 两次选择的对象不同 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for g,v in s.items():
        a,t,c = v["base"],v["step512"],v["change"]["both"]
        lines.append(f"| {NAMES[g]} | {v['n']} | {a['orig']['correct']} → {t['orig']['correct']} | "
                     f"{a['swap']['correct']} → {t['swap']['correct']} | {a['both']} → {t['both']} | "
                     f"+{len(c['gained'])} / −{len(c['lost'])} | {a['inconsistent']} → {t['inconsistent']} |")
    lines += ["","NYU 交换选项所指物体，正确字母要翻转。BLINK 图中 A/B 标记固定，只交换两行文字的先后，正确字母不变。"
              "同一道题的两次回答配对统计。开发集仅作回看。","",
              "## 2　哪些变化也会在灰图上发生？","",
              "表 2　原图和灰图的选择变化。灰图保留题目、分辨率与选项，没有可判断的深度关系。灰图命中只指与原图标签相同。","",
              "| 数据 / 顺序 | 正解 A 数 | 原图选 A | 灰图选 A | 灰图命中 | 原图改对 / 改错 | A→B / B→A | 灰图同步改选 | 原图减灰图命中率（百分点） |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g,v in s.items():
        for o,label in zip(ORDERS, ("原","换")):
            a,t,c = v["base"][o],v["step512"][o],v["change"][o]
            lines.append(f"| {NAMES[g]} / {label} | {a['gold_A']} | {a['rgb_A']} → {t['rgb_A']} | "
                         f"{a['gray_A']} → {t['gray_A']} | {a['gray_match']} → {t['gray_match']} | "
                         f"{len(c['gained'])} / {len(c['lost'])} | {c['A→B']} / {c['B→A']} | {c['gray_same_move']} | "
                         f"{a['gap_pp']:.1f} → {t['gap_pp']:.1f} |")
    lines += ["","同步改选指同一题、同一排列在原图与灰图上发生相同方向的选项变化。"
              "这能揭示选择偏好，不能据此认定某一次预测完全没用图。","",
              "按正确字母拆开 BLINK 原顺序，正确项为 A 的题从 "
              f"{b['base']['orig']['by_label']['A']}/64 变为 {b['step512']['orig']['by_label']['A']}/64，"
              f"正确项为 B 的题从 {b['base']['orig']['by_label']['B']}/60 变为 {b['step512']['orig']['by_label']['B']}/60。"
              "因此需结合两种顺序下的表现判断提升能否保持。","",
              "## 3　视觉证据和选项偏好","",
              "表 3　首位置诊断。Δvis 为原图正确选项起始概率的自然对数减去灰图对应值，再对题目取平均。正值表示原图提高了这项的概率。","",
              "| 数据 / 顺序 | 平均 Δvis（nat） | 换成灰图后改选数 | 原图首位平局 | 灰图首位平局 | 原图 AUC | 灰图 AUC |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for g,v in s.items():
        for o,label in zip(ORDERS, ("原","换")):
            a,t = v["base"][o],v["step512"][o]
            aucs = [f"{a[k]:.4f} → {t[k]:.4f}" if k in a else "—" for k in ("rgb_auc","gray_auc")]
            lines.append(f"| {NAMES[g]} / {label} | {a['delta']:.3f} → {t['delta']:.3f} | "
                         f"{a['gray_flips']} → {t['gray_flips']} | {a['rgb_ties']} → {t['rgb_ties']} | "
                         f"{a['gray_ties']} → {t['gray_ties']} | {aucs[0]} | {aucs[1]} |")
    lines += ["","- BLINK 有些输出以括号开头。把 A 与 (A 两个首 token 的全词表概率相加，B 同理。"
              "该指标只覆盖四种开头，不等同于完整回答概率。所有生成结果均可解析。表 1、2 以实际生成计分。",
              "- BLINK 每种顺序的题面文字相同。按 log[P(A 开头)/P(B 开头)] 排序，AUC 衡量随机取一张正确项为 A 的图，"
              "其分数超过一张正确项为 B 的图的概率，平局计一半。全部分数统一加常数不会改善 AUC。"
              "NYU 每题物体名称不同，故不把跨题排序当作相同提示下的视觉诊断。",
              "- 首位平局指四个候选 token 里最高分并列。保留贪心生成结果，另报告去除任何一次原图平局后的共同子集。","",
              "## 4　敏感性与边界",""]
    for g,v in s.items():
        clean = v["no_rgb_ties"]
        lines.append(f"- {NAMES[g]}排除平局后剩 {clean['n']} 题，双序都对 {clean['base']} → {clean['step512']}。")
    lines += ["", "BLINK 探索性双侧精确 McNemar 检验，分别按题统计原序、换序和双序都对的得失，未做多重校正。"
              + "三个 p 值依次为 " + "、".join(f"{b['change'][o]['paired_p']:.4f}" for o in (*ORDERS,"both"))+"。",
              "去平局结果只作敏感性检查，排除样本会改变难度分布。灰图同时改变了视觉内容和输入分布。","",
              "本轮固定第 512 步，未根据这些结果调参。训练用答案筛选了 7 道题，损失不直接使用答案。"
              "NYU 留出场景与训练、开发场景无交集。两套评测此前均已查看，单种子结果不等同于独立盲测。"
              "历史 264 条外部基座输出与 128 条开发集输出已逐条核对。","",
              "## 5　逐题复查","",
              "表 4　NYU 全部原图改选。箭头表示训练前后，灰图用相同选项。","",
              "| 数据 | 场景 | 排列 | 目标 | 正确项 | 原图 | 灰图 | 首位原图平局 |","|---|---|---|---|---|---|---|---|"]
    for row in pairs:
        for o in ORDERS:
            if row["group"]!="blink" and row[o+"_rgb"] in ("A→B","B→A"):
                lines.append(f"| {NAMES[row['group']]} | {row['id']} | {o} | {row['target']} | "
                             f"{row[o+'_gold']} | {row[o+'_rgb']} | {row[o+'_gray']} | {row['rgb_ties'] or '无'} |")
    lines += ["","[逐题筛选](index.html) · [按题配对](pairs.csv) · [原始回答](scores.csv) · [首位置 log p](tokens.csv)"]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    s,pairs = analyze(load(args.out))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream,fieldnames=list(pairs[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(pairs)
    view = Path(__file__).with_name("phase86_view.html").read_text(encoding="utf-8")
    payload = json.dumps({"summary":s,"pairs":pairs}, ensure_ascii=False).replace("<","\\u003c")
    files = {"report.md":markdown(s,pairs), "pairs.csv":"\ufeff"+stream.getvalue(),
             "index.html":view.replace("@@DATA@@",payload), "summary.json":json.dumps(s,ensure_ascii=False,indent=2)+"\n"}
    for name, content in files.items():
        path = args.out/name
        if args.check:
            require(path.read_bytes()==content.encode("utf-8"),"Stale "+name)
        else:
            path.write_bytes(content.encode("utf-8"))
    print("Phase 8.6 verified:",len(pairs),"paired questions, 392 historical matches")


if __name__=="__main__":
    main()
