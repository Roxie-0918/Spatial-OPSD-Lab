"""Compare three train-only NYU probes without reloading the model."""
import json
from pathlib import Path
from collections import Counter


def build(data):
    records = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["examples"]
    assert len({s["scene"] for s in records}) == len(records)
    meta = {s["id"]: s for s in records if s["split"] == "train"}
    modes = {"plain": "原图", "gray": "纯灰图", "privileged": "原图＋真实深度", "wrong": "原图＋交换深度"}
    conditions = [("", "原顺序"), ("-swapped", "只换选项"), ("-swapped-reversed", "选项与说明同步换序")]
    runs, links = [], []
    models = set()
    for suffix, name in conditions:
        file = max(data.glob(f"teacher-probe-train{suffix}-[0-9]*.json"))
        raw = json.loads(file.read_text(encoding="utf-8"))
        assert raw["split"] == "train"
        assert bool(raw.get("swapped_options")) == bool(suffix)
        assert bool(raw.get("reversed_evidence")) == suffix.endswith("reversed")
        models.add(raw["model"])
        rows = {r["id"]: r for r in raw["examples"]}
        assert rows.keys() == meta.keys() and len(rows) == len(raw["examples"])
        for key, r in rows.items():
            assert r["scene"] == meta[key]["scene"]
            assert (r["gold"] != meta[key]["answer"]) == bool(suffix)
            assert all(r[m]["choice"] in ("A", "B") for m in modes)
        runs.append(rows)
        links.append(f"[{name}]({file.name})")
    assert len(models) == 1
    n = len(meta)
    lines = [
        "# NYU Depth V2 · 深度提示能帮模型答对吗？", "",
        f"模型 {Path(models.pop()).name}。用同一个模型做推理，无权重更新。开发集 {n} 个场景，留出 {len(records)-n} 个场景未参与推理。",
        "每题比较两个物体可见表面沿相机视轴的深度中位数，数值较小的更近。题目由本项目构建。", "",
        "| 输入 | 原顺序 | 只换选项 | 选项与说明同步换序 | 两种对齐顺序都答对 |",
        "|---|---:|---:|---:|---:|",
    ]
    def ok(i, key, m):
        r = runs[i][key]
        return r[m]["choice"] == r["gold"]
    for m, label in modes.items():
        counts = [sum(ok(i,k,m) for k in meta) for i in range(3)]
        counts.append(sum(ok(0,k,m) and ok(2,k,m) for k in meta))
        lines.append(f"| {label} | " + " | ".join(f"{v}/{n}" for v in counts) + " |")
    lines += ["", "只换选项时，深度说明仍按原顺序列出。同步换序时，说明也按新的 A、B 顺序列出。两者都保留物体与数值的对应关系。交换深度组则故意把两个数值对调。", "",
              "## 哪些题因真实深度提示而改变？", ""]
    changed = set()
    for i, (_, name) in enumerate(conditions):
        fixed = [k for k in meta if not ok(i,k,"plain") and ok(i,k,"privileged")]
        hurt = [k for k in meta if ok(i,k,"plain") and not ok(i,k,"privileged")]
        changed.update(fixed + hurt)
        lines.append(f"- {name}，改对 {len(fixed)} 题，改错 {len(hurt)} 题。")
    for k in sorted(changed):
        a, b = meta[k]["options"]
        lines += ["", f"### {k}", "", f"![{k}]({meta[k]['image']})", "",
                  f"原顺序为 A. {a['name']}（{a['depth_m']:.3f} m）和 B. {b['name']}（{b['depth_m']:.3f} m）。",
                  "", "| 顺序 | 正解 | 原图 | 灰图 | 真实深度 | 交换深度 |", "|---|---|---|---|---|---|"]
        for i, (_, name) in enumerate(conditions):
            r = runs[i][k]
            lines.append(f"| {name} | {r['gold']} | " + " | ".join(r[m]["output"] for m in modes) + " |")
    lines += ["", "## 全部开发题", "", "各格依次显示原顺序、只换选项、同步换序的答案字母。换序后正确字母也会翻转。", "",
              "| 图片 | 正解 | 原图 | 灰图 | 真实深度 | 交换深度 |", "|---|---|---|---|---|---|"]
    for k in meta:
        cols = [" / ".join(run[k]["gold"] for run in runs)]
        cols.extend(" / ".join(run[k][m]["choice"] for run in runs) for m in modes)
        lines.append(f"| [{k}]({meta[k]['image']}) | " + " | ".join(cols) + " |")
    lines += ["", "原始输出见 " + "、".join(links) + "。", ""]
    (data / "report.md").write_text("\n".join(lines), encoding="utf-8")
    for split in ("train", "eval"):
        print(split, Counter(s["answer"] for s in records if s["split"] == split))


if __name__ == "__main__":
    build(Path(__file__).resolve().parent / "runs" / "nyu-pilot")
