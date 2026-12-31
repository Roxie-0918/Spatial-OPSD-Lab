"""Phase 9.4 regression and negative checks. No GPU or raw images needed."""
import unittest
from phase94_report import (D,read,check_manifest,grids,real,summarize,interval,corner,confirmation,
                            KEYS,group_scores)


class Transfer(unittest.TestCase):
    def test_new_glyphs_and_targets(self):
        m=read(D/"manifest.json")
        index=check_manifest(m)
        for i in range(40):
            for v in "AB":
                for kind in ("short","side","detour"):
                    a,b=[index[f"{i:02d}-{n}-{v}-{kind}"] for n in (3,5)]
                    self.assertEqual((a["prompt"],a["gold"]),(b["prompt"],b["gold"]))
        m["rows"][0]["gold"]="bad"
        with self.assertRaises(ValueError):
            check_manifest(m)

    def test_pair_failure(self):
        rows=[dict(task="3-short",group=0,gold=d,**{k:"4" for k in KEYS}) for d in "42"]
        self.assertEqual(group_scores(rows)["3-short","base"][0],(0,1))
        with self.assertRaises(ValueError):
            group_scores(rows[:1])

    def test_repeated_images(self):
        rows=[dict(task="count",group="same",gold=d,**{k:"4" for k in KEYS}) for d in "42"]
        self.assertEqual(group_scores(rows)["count","base"]["same"],(1,2))
        self.assertEqual(interval({0:(1,2)},{0:(0,2)})["low"],50)
        with self.assertRaises(ValueError):
            interval({0:(1,1)},{1:(1,1)})

    def test_frozen_outputs(self):
        rows,m=grids()
        extra,trace=corner(m,rows)
        self.assertEqual(len(trace),400)
        self.assertEqual(extra["base"]["n"],30)
        stats,_=summarize(rows+real("count")[0]+real("coco")[0])
        self.assertEqual(stats["count"]["base"]["hits"],407)
        self.assertEqual(stats["count"]["base"]["clusters"],485)
        self.assertEqual(stats["3-short-coord"]["base"]["hits"],40)
        for task,cells in stats.items():
            for v in cells.values():
                if task!="count":
                    self.assertLessEqual(2*v["hits"],v["single"])
                    self.assertLessEqual(v["single"],v["n"]+v["hits"])

    def test_independent_intervention(self):
        result,trace=confirmation(read(D/"manifest.json"))
        self.assertEqual(len(trace),400)
        for v in result["scores"].values():
            for key in ("outer","other","inner"):
                self.assertLessEqual(v[key+"_follow"],v[key+"_change"])


if __name__=="__main__":
    unittest.main()
