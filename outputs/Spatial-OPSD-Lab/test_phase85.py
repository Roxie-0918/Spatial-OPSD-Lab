"""Regression and consistency checks for the seven-scene overfit experiment."""
import csv
import json
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parent/"runs/phase85-01"


class Checkpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT/"scores.csv").open(encoding="utf-8-sig",newline="") as f:
            cls.rows=list(csv.DictReader(f))
        cls.summary=json.loads((ROOT/"summary.json").read_text(encoding="utf-8"))

    def test_reference_and_coverage(self):
        self.assertEqual(len(self.rows),1600)
        keys={(r["id"],r["step"],r["order"]) for r in self.rows}
        self.assertEqual(len(keys),1600)
        self.assertEqual({r["step"] for r in self.rows},{"0","32","128","256","512"})
        base={g:self.summary["scores"][g]["0"]["both"] for g in ("focus","other","dev")}
        self.assertEqual(base,dict(focus=0,other=115,dev=27))
        self.assertEqual(sorted(self.summary["training"]["512"]["exposures"].values()),[73]*6+[74])

    def test_order_and_scene_accounting(self):
        for name,marks in self.summary["scores"].items():
            base={}
            for step in ("0","32","128","256","512"):
                rows=[r for r in self.rows if r["step"]==step and r["group"]==name]
                pairs={(r["id"],r["order"]):r for r in rows}
                seen=set(sid for sid,_ in pairs)
                passed=set()
                confident=set()
                for sid in seen:
                    a,b=pairs[sid,"orig"],pairs[sid,"swap"]
                    self.assertEqual((a["A"],a["B"],a["gold"]),(b["B"],b["A"],b["gold"]))
                    if a["prediction"]==b["prediction"]==a["gold"]:
                        passed.add(sid)
                        if min(float(a["p_gold"]),float(b["p_gold"]))>.5:
                            confident.add(sid)
                if step=="0":
                    base=passed
                m=marks[step]
                self.assertEqual(len(seen),m["n"])
                self.assertEqual(len(passed),m["both"])
                self.assertEqual(len(confident),m["strict"])
                self.assertEqual(sorted(passed-base),m["gained"])
                self.assertEqual(sorted(base-passed),m["lost"])
                self.assertEqual(m["correct"],sum(r["gold"]==r["prediction"] for r in rows))
                self.assertEqual(m["correct"],marks["0"]["correct"]+m["fixed_orders"]-m["lost_orders"])

    def test_trajectory_order(self):
        with (ROOT/"trajectory.csv").open(encoding="utf-8-sig",newline="") as f:
            trace=list(csv.DictReader(f))
        self.assertEqual([int(r["update"]) for r in trace],list(range(1,513)))
        self.assertEqual([r["id"] for r in trace],json.loads((ROOT/"schedule.json").read_text()))
        for i in range(0,511,7):
            self.assertEqual(len({r["id"] for r in trace[i:i+7]}),7)


if __name__=="__main__":
    unittest.main()
