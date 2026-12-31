"""Offline tests for path order and paired scene analysis."""
import unittest
from phase93_report import (D, M, SEEDS, audit_run, check_splits, paired_interval, directions,
                            target, analyze, baseline, measure)


class OrderStudy(unittest.TestCase):
    def test_endpoint(self):
        for x in ("left","right"):
            for y in ("up","down"):
                a = directions(f"cell {x}, then one cell {y}.")
                b = directions(f"cell {y}, then one cell {x}.")
                expected = (0 if y=="up" else 6)+(0 if x=="left" else 2)
                self.assertEqual(target(a),target(b))
                self.assertEqual(target(b),expected)
        with self.assertRaises(ValueError):
            directions("cell up, then one cell down.")

    def test_matched_runs(self):
        check_splits()
        for seed in SEEDS:
            self.assertEqual(audit_run(M,seed)["responses"],240)
            self.assertEqual(audit_run(D,seed)["responses"],480)

    def test_equal_is_not_correct(self):
        items = [dict(group="fresh",pair="p",first="1",reverse="1",both=int(g=="1"),changed=0,
                      gold=g,path="右→上") for g in ("1","2")]
        score = measure(items)
        self.assertEqual((score["changed"],score["both"],score["all4"]),(0,1,0))

    def test_cluster_weight(self):
        r = [dict(seed=seed,arm=arm,pair=p,both=int(arm=="mixed" and i==1))
             for seed in SEEDS for arm in ("original","mixed") for p in ("a","b") for i in (0,1)]
        delta = paired_interval(r,"original","mixed")
        self.assertEqual([delta[k] for k in ("delta_pp","low","high")],[50.0]*3)

    def test_frozen(self):
        s,rows = analyze()
        self.assertEqual(len(rows),2640)
        self.assertEqual(len(s["final"]["scores"]),10)
        self.assertEqual([row["both"] for row in s["fresh"]["scores"] if row["arm"]=="mixed"],[40,39,38])
        self.assertEqual(s["fresh"]["intervals"]["mixed-original"]["delta_pp"],3.75)
        self.assertGreater(baseline(rows),0)
        for row in s["final"]["scores"]:
            self.assertEqual(row["n"],160)
            self.assertLessEqual(2*row["all4"],row["both"])
            self.assertEqual(row["horizontal"]+row["vertical"],row["first"]+row["reverse"])


if __name__=="__main__":
    unittest.main()
