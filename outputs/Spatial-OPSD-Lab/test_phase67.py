import unittest
from collections import Counter

from phase67_gate import decision, schedules, freeze
from phase67_report import audit, transfer


class TestGate(unittest.TestCase):
    def test_conflict_tie_and_support(self):
        def accept(p,q,w):
            return decision(dict(teacher_pa=p,both_pa=q,wrong_pa=w))["keep"]
        self.assertTrue(accept(.85,.75,.35))
        self.assertTrue(accept(.15,.25,.65))
        self.assertFalse(accept(.85,.5,.35))
        self.assertFalse(accept(.85,.3,.35))
        self.assertFalse(accept(.85,.75,.83))
        self.assertFalse(accept(.5,.75,.35))
        self.assertFalse(accept(.15,.25,.01))
        with self.assertRaises(ValueError):
            accept(.85,.75,float("nan"))

    def test_matched_budget_and_common_positions(self):
        plan=freeze()
        a,b=plan["groups"]["gate"],plan["groups"]["kl"]
        self.assertEqual(len(a),len(b))
        schedule=schedules(plan["groups"],42)
        common=set(a)&set(b)
        for arm in ("gate","kl"):
            seq=schedule[arm]
            self.assertEqual(len(seq),128)
            self.assertEqual(set(seq),set(plan["groups"][arm]))
            self.assertEqual(set(Counter(seq).values()),{5,6})
            for i in range(0,len(seq),4):
                self.assertEqual(len(set(seq[i:i+4])),4)
        for x,y in zip(schedule["gate"],schedule["kl"],strict=True):
            if x in common or y in common:
                self.assertEqual(x,y)

    def test_teacher_errors_and_partial_help(self):
        def row(s,t,p):
            return dict(teacher_forced=t,gold="bed",correct=s,p_gold=p)
        r={("x","orig"):row(0,"bed",.4),("x","swap"):row(1,"chair",.6),
           ("y","orig"):row(1,"bed",.9),("y","swap"):row(0,"bed",.1)}
        a=audit(r,["x","y"])
        self.assertEqual(a["opportunities"],["y"])
        self.assertEqual((a["useful"],a["harmful"],a["teacher_both"]),(2,1,1))
        new=dict(r)
        new["y","swap"]=row(0,"bed",.35)
        t=transfer(new,r,[("y","swap")])
        self.assertEqual(t["fixed"],0)
        self.assertAlmostEqual(t["mean_delta"],.25)


if __name__=="__main__":
    unittest.main()
