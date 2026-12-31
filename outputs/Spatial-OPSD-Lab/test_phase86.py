"""Offline checks for the paired protocol and the frozen Phase 8.6 run."""
from pathlib import Path
import math
import unittest
from phase86_report import analyze, auc, exact_p, load, score, validate_pair


class Phase86(unittest.TestCase):
    def test_mapping(self):
        orig = dict(group="nyu", A="desk", B="sofa", gold="B")
        other = dict(A="sofa",B="desk",gold="A")
        validate_pair(orig,other)
        with self.assertRaises(ValueError):
            validate_pair(orig,dict(other,gold="B"))
        blink = dict(group="blink",A="A",B="B",gold="A")
        validate_pair(blink,blink)
        with self.assertRaises(ValueError):
            validate_pair(blink,dict(blink,gold="B"))

    def test_format(self):
        row = dict(group="blink",gold="B",rgb_choice="B",rgb_first="5349",rgb_raw="(B) B is closer",
                   rgb_logp_A=math.log(.2),rgb_logp_B=math.log(.1))
        tokens = {f"rgb_{i}":math.log(x) for i,x in zip((32,33,4346,5349),(.2,.1,.1,.5))}
        self.assertAlmostEqual(score(row,tokens,"rgb")["logp"],math.log(.6))
        with self.assertRaises(ValueError):
            score(dict(row,rgb_raw="(B) A is closer"),tokens,"rgb")

    def test_auc_and_exact(self):
        for shift in (0,17):
            rows = [dict(gold=g,rgb=dict(margin=m+shift)) for g,m in zip("AABB",[1,2,0,1])]
            self.assertEqual(auc(rows,"rgb"),.875)
        self.assertEqual(exact_p(0,0),1)
        self.assertEqual(exact_p(3,0),.25)
        self.assertEqual(exact_p(16,17),1)

    def test_frozen_run(self):
        s, pairs = analyze(load(Path(__file__).parent/"runs/phase86-01"))
        self.assertEqual(len(pairs),172)
        b = s["blink"]
        self.assertEqual([b[m]["both"] for m in ("base","step512")],[83,84])
        self.assertEqual(b["no_rgb_ties"],dict(n=104,base=72,step512=70))
        self.assertEqual(b["change"]["orig"]["gray_same_move"],45)
        self.assertEqual(b["step512"]["orig"]["by_label"],{"A":47,"B":59})
        self.assertEqual(s["nyu"]["change"]["swap"]["gained"],["nyu-1015"])
        self.assertEqual(s["dev"]["change"]["both"]["gained"],["nyu-0305"])


if __name__=="__main__":
    unittest.main()
