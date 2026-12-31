import unittest
from collections import Counter
from scenes import MODES, SIZE, COLORS, samples, render, prompt
from PIL import ImageColor

class PairedTests(unittest.TestCase):
    def test_stimuli(self):
        data=list(samples())
        self.assertEqual(data,list(samples()))
        self.assertEqual(len(data),96)
        self.assertEqual(len({render(s).tobytes() for s in data}),len(data))
        for a,b in zip(data[::2],data[1::2]):
            self.assertEqual(a["pair"],b["pair"])
            self.assertEqual(a["options"],b["options"])
            self.assertNotEqual(a["gold"],b["gold"])
            self.assertEqual(prompt(a,"priv"),prompt(b,"wrong"))
            for m in ("normal","normal_plus","gray","gray_plus"):
                self.assertEqual(prompt(a,m),prompt(b,m))
            for s in (a,b):
                original=render(s)
                self.assertEqual(original.size,(SIZE,SIZE))
                self.assertEqual(render(s,True).getcolors(),[(SIZE**2,(128,128,128))])
                for color,xy in s["centers"].items():
                    self.assertEqual(original.getpixel(xy),ImageColor.getrgb(COLORS[color]))
                self.assertEqual(prompt(s,"normal"),prompt(s,"gray"))
                self.assertEqual(prompt(s,"normal_plus"),prompt(s,"gray_plus"))
                for m in MODES:
                    self.assertEqual("Auxiliary" in prompt(s,m)[0],m in ("priv","wrong"))
                    self.assertEqual("Cannot determine" in prompt(s,m)[0],m.endswith("_plus"))
    def test_balance(self):
        c=Counter((s["task"],s["level"],s["gold"]) for s in samples())
        self.assertEqual(len(c),12)
        self.assertEqual(set(c.values()),{8})
        with self.assertRaises(ValueError):
            list(samples(7))
    def test_scoring(self):
        from report import summarize
        ds=list(samples(4))
        rows=[]
        for s in ds:
            for m in MODES:
                pred={"gray":"A","gray_plus":"C","wrong":"A"}.get(m,s["gold"])
                rows.append(dict(s,mode=m,pred=pred,option_mass=1.0,expected="C" if m=="gray_plus" else s["gold"]))
        res=summarize(rows)
        self.assertEqual(res["pair_accuracy"],1)
        self.assertEqual(res["gray"],.5)
        self.assertEqual(res["gray_plus"],1)
        self.assertEqual(res["delta_vis"],.5)
        self.assertEqual(res["wrong_cost"],.5)
        self.assertEqual(res["delta_priv"],0)
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

if __name__=="__main__":
    unittest.main()
