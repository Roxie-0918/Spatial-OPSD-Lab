"""Offline regression checks for the fixed Phase 6.8 experiment."""
import unittest
from math import isclose

import phase81 as p


class TestMatchedScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.external, cls.by, cls.schedule = p.load(p.SOURCE)
        cls.logs = p.signals(p.SOURCE, cls.by, cls.schedule)
        cls.s = p.analyze(cls.rows, cls.external, cls.logs)

    def test_missing_or_duplicate_arm(self):
        rows = p.csv_rows(p.SOURCE/"scores.csv")
        for invalid in (rows[:-1], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                p.matched(invalid)
        self.assertEqual(p.matched(rows), p.matched(rows[::-1]))

    def test_swapped_and_tied(self):
        r = self.by["nyu-1100","swap"]
        self.assertEqual((r["B"], r["gold"], r["pcgrad_choice"]), ("bookshelf","bookshelf","door"))
        self.assertAlmostEqual(r["pcgrad_margin_pp"], -43.24533, places=4)
        r = self.by["nyu-0355","orig"]
        self.assertEqual((r["base_tie"],r["pcgrad_tie"],r["pcgrad_correct"]), (1,1,0))
        self.assertEqual(r["pcgrad_margin_pp"], 0)
        self.assertEqual(sum(r["ordinary_tie"] for r in self.external), 1)

    def test_kl_accounting(self):
        g = self.s["choices"]
        wrong = g["dev_wrong"]["pcgrad"]
        self.assertEqual([wrong[k] for k in ("n","scenes","up","flat","down","fixed","teacher_right")],
                         [8,5,2,2,4,0,2])
        total = g["dev_right"]["pcgrad"]["kl_drop_sum"] + wrong["kl_drop_sum"]
        scores = p.read(p.SOURCE/"summary.json")["scores"]["dev"]
        self.assertAlmostEqual(total / 64, scores["base"]["mean_kl"]-scores["pcgrad"]["mean_kl"])
        self.assertEqual(sum(r["base_choice"]!=r[a+"_choice"] for a in p.ARMS[1:]
                             for r in self.rows+self.external),0)

    def test_exposures_and_gradient_join(self):
        self.assertEqual(len(self.logs),512)
        for a, count in (("ordinary",29),("pcgrad",24)):
            train = self.s["training"][a]
            self.assertEqual((train["wrong"]["n"],train["wrong"]["positive"]),(41,count))
            self.assertTrue(isclose(sum(t["loss_fraction"] for t in train.values()),1))
        with self.assertRaises(ValueError):
            p.signals(p.SOURCE,self.by,self.schedule[::-1])


if __name__ == "__main__":
    unittest.main()
