import unittest
from phase65_report import compare


class PairedEvaluation(unittest.TestCase):
    def test_paired_gains_can_cancel(self):
        def result(preds):
            return {(str(i//2),"plain",("orig","swap")[i%2]):
                    dict(predicted=p,text=p,correct=int(p=="sofa"),strict=1,tv=0.,kl=0.)
                    for i,p in enumerate(preds)}
        a=result(["sofa","sofa","chair","sofa"])
        b=result(["chair","sofa","sofa","sofa"])
        scores=compare(b,a)
        self.assertEqual(scores["both"],1)
        self.assertEqual(scores["gained"],["1"])
        self.assertEqual(scores["lost"],["0"])
        self.assertEqual(scores["changed"],2)
        b.popitem()
        with self.assertRaises(ValueError):
            compare(b,a)

    def test_text_and_probability_changes_are_separate(self):
        base={("scene","letter",o):dict(predicted="sofa",text="A" if o=="orig" else "B",
                                       correct=1,strict=1,kl=.2,tv=0.) for o in ("orig","swap")}
        new={k:dict(r) for k,r in base.items()}
        new["scene","letter","orig"].update(text="A. sofa",strict=0,kl=.1,tv=.01)
        scores=compare(new,base)
        self.assertEqual((scores["raw_changed"], scores["changed"],scores["kl_down"]),(1,0,1))
        self.assertEqual(scores["both"],1)
        self.assertEqual(scores["mean_tv"],.005)


if __name__=="__main__":
    unittest.main()
