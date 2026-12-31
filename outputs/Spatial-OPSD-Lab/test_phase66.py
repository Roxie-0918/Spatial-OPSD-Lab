"""Tests for paired scoring and gray-image controls. No model needed."""
import unittest
from phase66_report import score, summarize


class Phase66Metrics(unittest.TestCase):
    meta=dict(options=[dict(name="chair"),dict(name="sofa")],answer="B")

    @staticmethod
    def part(pa):
        return dict(pa=pa,mass=.99,tie=pa==.5,choice="A" if pa>=.5 else "B")

    def example(self,order,text,pa,gray,kl=.1):
        raw=dict(epoch=1,split="dev",id="x",order=order,text=text,eos=True,
                 kl=kl,rgb=self.part(pa),teacher=self.part(pa),gray=self.part(gray))
        return score(raw,self.meta)

    def test_swap_and_sign(self):
        a=self.example("orig","B. sofa",.2,.75)
        b=self.example("swap","A",.8,.25)
        self.assertEqual(a["predicted"],b["predicted"])
        self.assertEqual(a["correct"],1)
        self.assertEqual(a["strict"],0)
        self.assertEqual(b["strict"],1)
        self.assertAlmostEqual(a["signed_vis"],.55)
        self.assertAlmostEqual(a["signed_vis"],b["signed_vis"])
        self.assertEqual(a["flip"],1)

    def test_tie_and_invalid(self):
        r=self.example("swap","A. chair",.5,.5)
        self.assertEqual((r["tie"],r["gray_tie"],r["correct"],r["predicted"]),(1,1,0,""))
        self.assertEqual(r["gray_correct"],1)
        z=self.example("orig","A",.7,.3)
        self.assertLess(z["signed_vis"],0)
        self.assertGreater(z["abs_vis"],0)

    def test_gains_losses_and_leave_one_scene_out(self):
        a=self.example("orig","B",.1,.6)
        b=self.example("swap","A",.9,.6)
        c=self.example("swap","B",.2,.6)
        old={("x","orig"):a,("x","swap"):b,("y","orig"):a,("y","swap"):c}
        now=dict(old)
        now["x","swap"]=dict(c,kl=.5)
        now["y","swap"]=dict(b,kl=.08)
        r=summarize(now,old)
        self.assertEqual((r["both"],r["gained"],r["lost"]),(1,["y"],["x"]))
        self.assertAlmostEqual(r["kl_omit_range"][0],-.01)
        self.assertAlmostEqual(r["kl_omit_range"][1],.2)
        del now["y","swap"]
        with self.assertRaises(ValueError):
            summarize(now,now)


if __name__=="__main__":
    unittest.main()
