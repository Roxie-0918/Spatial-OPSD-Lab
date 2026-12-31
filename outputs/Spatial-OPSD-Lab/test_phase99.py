"""Unit and artifact checks for the 9.9 counterfactual comparison."""
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from phase99_design import (assign,reliable,layouts,ROOT,TRAIN,read,SPEC,PREVIOUS)
from phase99_report import transitions,metric_rows
from phase99_audit import train_labels,training,check_panel,verify_teachers
from phase9_report import LAB,verify_data_source


class TestCorrection(unittest.TestCase):
    def test_ranking(self):
        values=[-1.,-.6,0.,1.]
        inv=assign("inverse",values,[1.]*4)
        self.assertEqual(inv,assign("correction",values,[1.]*4))
        self.assertEqual(inv,sorted(inv,reverse=True))
        self.assertEqual(assign("correction",values,[0.]*4),[1.]*4)
        self.assertEqual(assign("inverse",[.5]*4,[1.]*4),[1.]*4)
        modified=assign("correction",values,[0.,1.,1.,1.])
        self.assertGreater(modified[1],modified[0])
        self.assertAlmostEqual(sum(modified),4)
        with self.assertRaises(ValueError):
            assign("correction",values,[float("nan")]*4)

    def test_teacher(self):
        x=dict(confidence=.8,tv_target=.75,tv_row=.1,tv_column=.2,tv_opposite=.3)
        self.assertAlmostEqual(reliable(x),.48)
        self.assertEqual(reliable(dict(x,tv_target=0)),0)
        self.assertEqual(reliable(dict(x,tv_row=1,tv_column=1,tv_opposite=1)),0)
        with self.assertRaises(ValueError):
            reliable(dict(x,tv_row=-.1))
        with self.assertRaises(ValueError):
            verify_teachers([dict(x,id="a",token=18,trust=.55)], [dict(id="a")])

    def test_new_split(self):
        rows=check_panel()
        self.assertEqual(len(rows),SPEC["n"])
        for j in [0,2,6,8]:
            sub=[r for r in layouts() if r["places"][0]==j]
            self.assertEqual(len(sub),30)
            self.assertEqual(Counter(r["grid"][j] for r in sub),Counter({str(d):3 for d in range(10)}))
            self.assertEqual(Counter(r["new"] for r in sub),Counter({str(d):3 for d in range(10)}))
            for r in sub:
                self.assertEqual(len(set(r["grid"]+r["new"])),10)

    def test_original_digits_not_given_to_gate(self):
        src=read(TRAIN/"split.json")["train"]
        self.assertTrue(all("gold" not in s for s in src))
        post=read(ROOT/"posthoc.json")
        self.assertEqual(len(train_labels(src,post)),240)
        post["labels"][0]["gold"]="x"
        with self.assertRaises(ValueError):
            train_labels(src,post)

    def test_matched_updates(self):
        fits,exposure,teacher=training()
        self.assertEqual(len(exposure),12)
        self.assertEqual(sum(v["steps"] for v in fits.values()),720)
        self.assertEqual(teacher["wrong"]+teacher["correct"],240)
        for k,v in fits.items():
            self.assertEqual(v["checks"],7)
            self.assertLessEqual(v["drift"],1e-6)
            self.assertEqual(v["answers"],240)

    def test_counting(self):
        r=dict(grid="012345678",new="9",places=[2,0,8,6])
        rows=[dict(id="0",order=o,view=v,raw=a) for o,vals in (("H","009"),("V","292"))
              for v,a in zip(("original","target","row"),vals)]
        x=metric_rows([r],rows)[0]
        self.assertEqual((x["row"],x["target"],x["both"],x["robust"]),(.5,.5,0,0))
        left=[dict(pos=0,both=v) for v in [0,1,1,0]]
        right=[dict(pos=0,both=v) for v in [1,0,0,0]]
        self.assertEqual(transitions(left,right),dict(gains=2,losses=1,net=1))
        with self.assertRaises(ValueError):
            metric_rows([r],rows[::-1])

    def test_data_snapshot(self):
        h=read(PREVIOUS/"protocol.json")["scripts"]["phase9_data.py"]
        old=(LAB/"snapshots/phase98_data.py.txt").read_bytes()
        with TemporaryDirectory() as folder,patch("phase9_report.LAB",Path(folder)):
            root=Path(folder)
            (root/"snapshots").mkdir()
            (root/"snapshots/phase98_data.py.txt").write_bytes(old)
            current=root/"phase9_data.py"
            current.write_bytes(old+b"\n# local study notes\n")
            verify_data_source(h)
            current.write_bytes(old+b"\nSEED = 999\n")
            with self.assertRaises(ValueError):
                verify_data_source(h)


if __name__=="__main__":
    unittest.main()
