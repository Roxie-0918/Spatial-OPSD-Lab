import unittest
from scenes import samples,prompt
from probe import make_prompts,MODES
from analyze_probe import metrics

class ProbeTests(unittest.TestCase):
    def test_interventions(self):
        # Use a synthetic word-count tokenizer. Real token lengths are
        # checked separately in the inference and analysis scripts.
        length=lambda s:len(s.replace(","," ").replace("="," ").replace("("," ").split())
        data=list(samples())
        for a,b in zip(data[::2],data[1::2]):
            p=make_prompts(a,length)
            q=make_prompts(b,length)
            self.assertEqual(p["normal"],prompt(a,"normal")[0])
            self.assertEqual(p["neutral"],q["neutral"])
            self.assertEqual(p["priv"],q["wrong"])
            self.assertEqual(p["focus"],q["focus_wrong"])
            self.assertNotEqual(p["focus"],q["focus"])
            self.assertEqual(length(p["priv"]),length(p["neutral"]))
            self.assertEqual(p["normal"],p["gray"])
    def test_swapped_answers(self):
        rows=[]
        for gold in "AB":
            r=dict(split="split",pair="p",gold=gold)
            for mode in MODES:
                r[mode]="A"
                r[mode+"_margin"]=0.
            r.update(priv=gold,wrong="AB"[int(gold=="A")])
            rows.append(r)
        results=metrics(rows)
        self.assertEqual(results["normal"]["both"],0)
        self.assertEqual(results["priv"]["both"],1)
        self.assertEqual(results["priv"]["rescue"],1)
        self.assertEqual(results["wrong"]["harm"],1)
        self.assertEqual(results["priv_vs_wrong"]["delta"],1)
if __name__=="__main__":
    unittest.main()
