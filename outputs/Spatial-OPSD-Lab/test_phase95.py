"""Offline tests for matched updates and counterfactual outcomes."""
import unittest
from phase95_report import analyze,bootstrap,measure
from phase95_audit import ROOT,KEYS,SEEDS,read,gate_summary,splits,endpoint


class Shortcut(unittest.TestCase):
    def test_source_snapshot(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from phase9_report import verify_data_source,sha
        with tempfile.TemporaryDirectory() as tmp,patch("phase9_report.LAB",Path(tmp)):
            snapshot=Path(tmp)/"snapshots/phase9_data.py.txt"
            snapshot.parent.mkdir()
            snapshot.write_bytes(b"n = 3\n")
            digest=sha(snapshot)
            source=Path(tmp)/"phase9_data.py"
            source.write_bytes(b"n = 3  # notes\n")
            verify_data_source(digest)
            source.write_bytes(b"n = 5  # modified\n")
            with self.assertRaises(ValueError):
                verify_data_source(digest)
            snapshot.write_bytes(b"n = 5\n")
            with self.assertRaises(ValueError):
                verify_data_source(digest)

    def test_endpoint(self):
        self.assertEqual(endpoint(5,["up","left"]),6)
        self.assertEqual(endpoint(5,["up","left"]*2),0)
        self.assertEqual(endpoint(5,["down","left","up","up"]),6)
        with self.assertRaises(ValueError):
            endpoint(3,["left","left"])

    def test_gate(self):
        train,records=splits()
        gates=read(ROOT/"gate.json")
        for block in gate_summary(train,gates):
            self.assertAlmostEqual(block["mean_scale"],1)
        gates[0]["scale"]=0.
        with self.assertRaises(ValueError):
            gate_summary(train,gates)

    def test_shortcut_behavior(self):
        _,records=splits()
        items={(r["task"],r["var"]):dict(r,perfect=r["gold"],stuck="?",corner=r["grid"][r["outer"]] if len(r["grid"])==25 else "?")
               for r in records if r["pair"]==0}
        self.assertEqual(measure(items,"perfect")["inner"],1)
        self.assertEqual(measure(items,"perfect")["shortcut"],0)
        self.assertEqual(measure(items,"corner")["inner"],0)
        self.assertEqual(measure(items,"corner")["shortcut"],1)
        for k in ("inner","shortcut"):
            self.assertEqual(measure(items,"stuck")[k],0)

    def test_bootstrap(self):
        self.assertEqual(bootstrap([1/3]*40),dict(pp=33.33,low=33.33,high=33.33))

    def test_full(self):
        result,rows,by_key=analyze()
        self.assertEqual(len(rows),480)
        self.assertEqual(len(by_key),19)
        self.assertEqual(sum(v["steps"] for v in result["training"].values()),18*120)
        for key in KEYS:
            self.assertEqual(len(by_key[key]),40)
            c=result["counts"][key]
            self.assertLessEqual(2*c["inner"],c["singles"])
            self.assertLessEqual(c["shortcut"],c["change_outer"])
            self.assertLessEqual(c["inner"],c["change_inner"])
        for seed in SEEDS:
            self.assertEqual(result["training"]["F-"+seed]["drift"],0)
        self.assertEqual(result["diagnostic"]["test_center"]["pair"],39)


if __name__=="__main__":
    unittest.main()
