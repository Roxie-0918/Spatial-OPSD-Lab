"""Final balanced replication, kept separate from Phase 8.8. Use prepare, infer, then report."""
import argparse
import csv
import json
from pathlib import Path
from phase87_lock import LAB, OUT, verify, read, require, sha, ARMS, ORDERS
from phase87_report import score, csv_rows, compare, validate_pair, decisions, csv_text

ROOT = LAB/"runs/nyu-812"
DEST = LAB/"runs/phase812-01"
PRIOR = ("nyu-pilot","nyu-128","nyu-88")
PLAN = dict(seed=8812,n=14,excluded=248,arms=list(ARMS),primary="step512 both correct at lambda 1 versus 0",
            secondary="base both correct at lambda 1 versus 0; generated base vs trained",
            tie="phase87 decision rule",test="paired exact two-sided McNemar")


def check_scenes():
    used = {r["scene"] for name in PRIOR for r in read(LAB/"runs"/name/"manifest.json")["examples"]}
    require(len(used)==PLAN["excluded"],"Wrong previous scene count")
    return used


def prepare_data(source):
    from expand_nyu import prepare
    lock = verify()
    require(not ROOT.exists() and not DEST.exists() and lock["weight"]==0,"Need a new run")
    used = check_scenes()
    prepare(argparse.Namespace(seed=PLAN["seed"],train=0,eval=PLAN["n"],source=source,output=ROOT),used)
    (ROOT/"contrast.jsonl").write_bytes(b"")
    m = read(ROOT/"manifest.json")
    old = {sha(p) for name in PRIOR for p in (LAB/"runs"/name/"images").glob("*.png")}
    for r in m["examples"]:
        digest = sha(ROOT/r["image"])
        require(r["scene"] not in used and digest not in old,"Repeated image or scene")
        r["image_sha256"] = digest
        used.add(r["scene"])
        old.add(digest)
    m.update(excluded=len(used)-len(m["examples"]),fresh=len(m["examples"]),contrast=0,
             lock_sha256=sha(OUT/"lock.json"),prepare_sha256=sha(Path(__file__)))
    (ROOT/"manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    protocol = dict(plan=PLAN,manifest_sha256=sha(ROOT/"manifest.json"),adapter=lock["adapter"],
                    inputs={r["id"]:r["image_sha256"] for r in m["examples"]})
    (ROOT/"plan.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    print("Locked",PLAN)


def infer():
    import phase88_eval
    plan = read(ROOT/"plan.json")
    require(plan["plan"]==PLAN and plan["manifest_sha256"]==sha(ROOT/"manifest.json"),"Plan changed")
    used = check_scenes()
    require(all(r["scene"] not in used for r in read(ROOT/"manifest.json")["examples"]),"Scene overlap")
    # Reuse the frozen inference code within this process only.
    phase88_eval.ROOT = ROOT
    phase88_eval.run(DEST)
    (DEST/"plan.json").write_bytes((ROOT/"plan.json").read_bytes())


def report(check):
    meta,plan = read(DEST/"verified.json"),read(DEST/"plan.json")
    require(plan["plan"]==PLAN and meta["fresh"]==PLAN["n"] and meta["excluded"]==PLAN["excluded"] and
            plan["manifest_sha256"]==meta["manifest_sha256"] and plan["adapter"]==verify()["adapter"]==meta["step512"]
            and sha(DEST/"scores.csv")==meta["scores_sha256"] and sha(OUT/"lock.json")==meta["lock_sha256"]
            and sha(LAB/"phase88_eval.py")==meta["script_sha256"],"Plan or input mismatch")
    data = {}
    previous = {r["image_sha256"] for r in csv_rows(LAB/"runs/phase88-01/scores.csv")}
    for r in csv_rows(DEST/"scores.csv"):
        key = r["arm"],r["id"],r["order"]
        require(key not in data and r["image_sha256"] not in previous and r["image_sha256"]==plan["inputs"][r["id"]],key)
        for v in ("rgb","gray"):
            r[v] = score(r,r,v)
        data[key] = r
    ids = sorted(plan["inputs"])
    require(len(data)==4*len(ids)==4*PLAN["n"] and len(set(plan["inputs"].values()))==len(ids),"Size mismatch")
    require(sum(data["base",i,"orig"]["gold"]=="A" for i in ids)==7,"Unbalanced")
    results,items = {},[]
    for arm in ARMS:
        correct = {mode:set() for mode in ("generated","zero","full")}
        for i in ids:
            rows = [data[arm,i,o] for o in ORDERS]
            validate_pair(*rows)
            require(all(r[k]==data["base",i,r["order"]][k] for r in rows for k in ("A","B","gold")),i)
            gold = "".join(r["gold"] for r in rows)
            row = dict(arm=arm,id=i,A=rows[0]["A"],B=rows[0]["B"],gold=gold)
            for mode,lam in zip(correct,(None,0,1)):
                choices,ties,_,_ = decisions(rows,lam)
                row[mode] = "".join(choices)
                row[mode+"_tie"] = int(any(ties))
                if row[mode]==gold:
                    correct[mode].add(i)
            items.append(row)
        results[arm] = {k:len(v) for k,v in correct.items()}
        results[arm]["change"] = compare(correct["zero"],correct["full"])
        if arm=="base":
            baseline = correct["generated"]
    results["training"] = compare(baseline,correct["generated"])
    lines = ["# Phase 8.12　剩余场景的独立复核","",
             "扣除 248 个已用场景，按原门槛找到 15 个合格场景。使用固定种子 8812 抽取其中 14 个，原顺序 A、B 正解各 7 个。"
             "这批场景与上一轮分开报告，同属 NYU 数据源，且此前挑选同题换图对影响了剩余场景构成。","",
             "主比较为第 512 步 λ=1 与 λ=0 的双序答对数。校正规则和训练权重均未改变。","",
             "表 1　14 个未用场景的双序正确数及完全校正相对零校正的配对变化。","",
             "| 模型 | 实际生成 | λ=0 | λ=1 | 新增 | 失去 | 双侧精确 p |","|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        v = results[a]
        c = v["change"]
        lines.append(f"| {a} | {v['generated']} | {v['zero']} | {v['full']} | {len(c['gained'])} | {len(c['lost'])} | {c['paired_p']:.3f} |")
    lines += ["","样本少，每道题对应约 7.14 个百分点。不能据此给出稳定收益的结论。"
              "在[逐题对照](pairs.csv)里，每格两个字母分别表示原顺序和换序。"]
    for name,content in (("pairs.csv",csv_text(items)),("summary.json",json.dumps(results,indent=2)+"\n"),
                         ("report.md","\n".join(lines)+"\n")):
        if check:
            require((DEST/name).read_bytes()==content.encode("utf-8"),"Stale "+name)
        else:
            (DEST/name).write_bytes(content.encode("utf-8"))
    print(results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","infer","report","check"])
    p.add_argument("--source",type=Path,default=Path.home()/"Downloads/nyu_depth_v2_labeled.mat")
    args = p.parse_args()
    if args.stage=="prepare":
        prepare_data(args.source)
    elif args.stage=="infer":
        infer()
    else:
        report(args.stage=="check")
