"""Offline regression and protocol tests, no GPU, image files or weights required."""
import unittest
from phase87_lock import select, verify, decide
from phase87_report import (LAB, NEW, TRAJ, OUT, INPUT, read, sha, enrich, load, analyze,
                            trajectory, format_check, placebo, decisions)


class Protocol(unittest.TestCase):
    def test_freeze(self):
        lock = verify()
        self.assertEqual(lock["weight"],0)
        self.assertEqual(lock["loo_weights"],{"0.0":32})
        with self.assertRaises(ValueError):
            select({"bad":[{"group":"new","arm":"step512"}]*2})

    def test_source_hashes(self):
        new = read(NEW/"verified.json")
        self.assertEqual(new["prepare_sha256"],sha(LAB/"phase88_prepare.py"))
        self.assertEqual(new["script_sha256"],sha(LAB/"phase88_eval.py"))
        self.assertEqual(read(TRAJ/"verified.json")["script_sha256"],sha(LAB/"phase89_eval.py"))
        self.assertEqual(new["lock_sha256"],sha(OUT/"lock.json"))

    def test_tie_and_alignment(self):
        self.assertEqual(decide(1e-12,"B"),"B")
        def row(a,margin):
            return dict(A=a,rgb_choice="A",rgb=dict(margin=margin),gray=dict(margin=0))
        self.assertEqual(decisions([row("desk",1),row("door",-3)],0)[2],2)
        self.assertEqual(decisions([row("A",1),row("A",-3)],0)[2],-1)


class Run(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lock = verify()
        cls.data = enrich(load(INPUT),lock)
        cls.results,_ = analyze(cls.data,lock)

    def test_new(self):
        s = self.results["new"]
        self.assertEqual(s["n"],64)
        self.assertEqual(s["training_change"]["greedy"]["gained"],["nyu-0275"])
        self.assertEqual(s["training_change"]["greedy"]["lost"],["nyu-0970"])
        self.assertEqual([s[a]["full"]["both"] for a in ("base","step512")],[58,57])
        self.assertEqual(s["step512"]["full"]["vs_zero"]["paired_p"],.25)
        for r in self.results.values():
            for a in ("base","step512"):
                self.assertEqual(r[a]["zero"]["ids"],r[a]["selected"]["ids"])

    def test_contrast(self):
        for a in ("base","step512"):
            self.assertEqual(self.results["contrast"][a]["greedy"]["both"],8)
            for order in ("orig","swap"):
                rows = [r for (m,g,_,o),r in self.data.items() if m==a and g=="contrast" and o==order]
                self.assertEqual(sum(r["gold"]==r["gray_choice"] for r in rows),4)

    def test_trace(self):
        trace = trajectory(self.data)
        self.assertEqual([v["orig"]["gray_A"] for v in trace.values()],[124,69,0,0,0])
        self.assertEqual([v["unstable"] for v in trace.values()],[11,11,12,12,32])
        self.assertEqual([r["both"] for r in format_check(self.data)],[79,86,78,81])

    def test_control(self):
        v = placebo(self.data,"new","step512")
        self.assertEqual(sum(v["histogram"].values()),2000)
        self.assertEqual(v["matched"],57)
        self.assertEqual(v["global_count"],54)
        self.assertEqual(v["at_least_matched"],46)


if __name__=="__main__":
    unittest.main()
