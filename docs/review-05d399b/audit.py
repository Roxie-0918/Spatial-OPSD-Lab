"""Read-only, post hoc diagnostics for the archived Phase 9.9 and 9.14 records.

Run with Python 3.11, -B -S. No GPU, external data, or model weights required.
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "outputs" / "Spatial-OPSD-Lab" / "runs"
GATE = RUNS / "phase99-01"
TOOL = RUNS / "phase914-01"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def gate():
    results = rows(GATE / "per_board.csv")
    index = {(r["model"], r["id"]): r for r in results}
    assert len(index) == len(results) == 13 * 120
    transitions = Counter()
    for (key, board), r in index.items():
        if key.startswith("correction-"):
            u = index[key.replace("correction-", "uniform-"), board]
            transitions[tuple(int(r[k]) - int(u[k]) for k in ("both", "robust"))] += 1
    assert sum(transitions.values()) == 360
    print("9.9 correction - uniform (delta both, delta robust):", transitions)
    exposure = rows(GATE / "exposure.csv")
    print("Rank changes by seed at fixed correction states:",
          [int(r["rank_changes"]) for r in exposure if r["model"].startswith("correction-")])


def shadow_position(raw):
    # Exploratory check only. Never substitute these results into the official scores.
    last = re.sub(r"[*`]", "", raw.strip().splitlines()[-1]).removeprefix("✅").strip()
    match = re.fullmatch(r"(?:Final row and column|Row, Column):\s*([1-5]),\s*([1-5])", last)
    if match:
        return (int(match[1]) - 1) * 5 + int(match[2]) - 1
    return None


def tools():
    boards = json.loads((TOOL / "manifest.json").read_text(encoding="utf-8"))["boards"]
    data = rows(TOOL / "per_group.csv")
    assert len(boards) == 32 and len(data) == 128
    pairs = Counter()
    for b in boards:
        d = b["digits"]
        pairs[sum(d.count(d[j]) == d.count(d[24-j]) == 1 for j in range(12))] += 1
    print("9.14 count of opposite pairs of singleton digits per original board:", pairs)
    for model in sorted({r["model"] for r in data}):
        records = [r for r in data if r["model"] == model]
        plans = {r["id"]: r for r in rows(TOOL / (model + ".csv")) if r["id"].startswith("plan-")}
        assert {int(r["id"]) for r in records} == set(range(32)) and len(records) == 32
        counts = Counter()
        failures, direct = [], []
        for row in records:
            i = int(row["id"])
            b = boards[i]
            target = b["target"]
            assert target == int(row["target"])
            if int(row["direct"]):
                direct.append(i)
            if max(abs(target // 5 - 2), abs(target % 5 - 2)) == 1:
                counts["inner"] += 1
                counts["inner_direct_changed"] += row["direct_0"] != row["direct_1"]
                counts["inner_crop_pass"] += int(row["planned"])
            if not int(row["valid"]):
                p = plans["plan-" + str(i)]
                counts["invalid"] += 1
                if not int(p["ended"]):
                    counts["no_EOS"] += 1
                else:
                    counts["shadow_correct"] += shadow_position(p["raw"]) == target
            elif not int(row["plan_ok"]):
                pos = int(row["predicted"])
                assert pos != target
                counts["wrong_cell"] += 1
                counts["both_read_wrong_cell_correctly"] += (
                    row["planned_0"] == row["planned_1"] == b["digits"][pos])
            elif not int(row["planned"]):
                failures.append(i)
            else:
                counts["passed"] += 1
        assert counts["invalid"] + counts["wrong_cell"] + len(failures) + counts["passed"] == 32
        print(model, dict(counts), "read failure IDs", failures, "direct pass IDs", direct)


if __name__ == "__main__":
    gate()
    tools()
