"""Offline invariants for the 9.6–9.8 experiments."""
import unittest
from phase96_report import panels,score,boot,decode
from phase97_report import auc
from phase98_design import weights
from phase98_report import measure,training,exposure


class TestPhase98(unittest.TestCase):
    def test_isolation(self):
        sets=panels()
        self.assertEqual([len(sets[k]) for k in ("confirm","dev","test")],[80,40,80])

    def test_order_and_replacement(self):
        r=dict(grid="012345678",new="9",places=[2,0,8,6])
        a=score(r,dict(original="0",target="9",row="9",column="2",opposite="9"))
        self.assertEqual([a[k] for k in ("hit","target","row","column","opposite")],[0,0,1,0,0])
        b=score(r,dict(original="2",target="9",row="2"))
        self.assertEqual((b["hit"],b["target"],b["retain_row"]),(1,1,1))
        with self.assertRaises(ValueError):
            decode([r],[])

    def test_resampling(self):
        self.assertEqual(boot([[0,0],[1,1]]),[50.,50.,50.])

    def test_auc(self):
        self.assertEqual(auc([1],[1]),.5)
        self.assertEqual(auc([1,2],[0,1]),.875)
        self.assertIsNone(auc([], [3]))

    def test_six_answers(self):
        r=dict(grid="012345678",new="9",places=[2,0,8,6])
        a=score(r,dict(original="2",target="9",row="2"))
        b=score(r,dict(original="2",target="2",row="2"))
        self.assertEqual(measure(dict(H=a,V=a))["robust"],1)
        x=measure(dict(H=a,V=b))
        self.assertEqual((x["both"],x["target"],x["robust"]),(1,.5,0))

    def test_training_records(self):
        runs=training()
        self.assertEqual(sum(x["steps"] for x in runs.values()),720)
        self.assertEqual(sum(x["answers"] for x in runs.values()),2880)
        self.assertEqual(len(exposure()),12)
        for k,x in runs.items():
            self.assertEqual(x["checks"],7)
            self.assertEqual(x["nonuniform"]==0,k.startswith("uniform-"))

    def test_batch_weights(self):
        self.assertEqual(weights([0.]*4),[1.]*4)
        for xs in ([1,1,2,3],[0,1,2,3],[-1,-1,-1,0]):
            w=weights(xs)
            self.assertAlmostEqual(sum(w),4)
            self.assertTrue(.5<=min(w)<max(w)<=1.5)
            self.assertEqual(w,sorted(w))
            self.assertEqual(w[::-1],weights(xs[::-1]))
        with self.assertRaises(ValueError):
            weights([1])
        with self.assertRaises(ValueError):
            weights([0,float("nan")])


if __name__=="__main__":
    unittest.main()
