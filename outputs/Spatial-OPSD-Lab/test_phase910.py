"""Tests for transfer scoring, interventions and tool use, no ML packages needed."""
import unittest
from copy import deepcopy
from phase910_design import designs,endpoint,ROOT,read
from phase910_audit import check_grid
from phase910_report import measure,units,outer,paired
from phase911_design import layouts,prompt
from phase911_report import measure as follow
from phase912_design import paths,parse
from phase912_report import decode
from phase913_design import terminal
from phase913_replay import normalize
from phase914_design import digit,layouts as long_layouts


class Transfer(unittest.TestCase):
    def test_paired_strict(self):
        d={v:dict(base=s,gold=g) for v,s,g in [("A","3","3"),("B","9.","9"),("C","8","3")]}
        self.assertEqual(measure("g5_short",d,"base")["single"],0.5)
        self.assertEqual(measure("g5_short",d,"base")["success"],0)
        d["B"]["base"]="9"
        self.assertEqual(measure("g5_short",d,"base")["success"],1)
        del d["C"]
        with self.assertRaises(ValueError):
            measure("g5_short",d,"base")

    def test_outer_control(self):
        d={"A":dict(base="1",gold="5"),"B":dict(base="2",gold="3"),"C":dict(base="2",gold="5")}
        far={"A":dict(gold="1"),"C":dict(gold="2")}
        self.assertEqual(outer(d,far,"base")["follow"],1)
        far["C"]["gold"]="5"
        with self.assertRaises(ValueError):
            outer(d,far,"base")

    def test_same_image_different_questions(self):
        rows=[dict(id=str(i),group="same",view="single",task="count") for i in range(2)]
        self.assertEqual(len(units(rows)),2)
        with self.assertRaises(ValueError):
            units([rows[0]]*2)

    def test_block_weight(self):
        self.assertEqual(paired([[1,1],[0]],4,100)[0],66.67)
        self.assertEqual(paired([[0],[0]],5,100),[0.,0.,0.])

    def test_nyu_exact_and_x_bounds(self):
        d={k:dict(gold="sofa",base="Sofa.") for k in ("orig","swap")}
        self.assertEqual(measure("nyu",d,"base")["success"],1)
        d["swap"]["base"]="couch"
        self.assertEqual(measure("nyu",d,"base")["success"],0)
        c={"orig":dict(gold="600",base="500"),"mirror":dict(gold="400",base="501")}
        self.assertEqual(measure("coco",c,"base")["single"],.5)

    def test_detect_bad_label(self):
        rows=read(ROOT/"manifest.json")["rows"]
        block=rows["small"]+rows["large"]
        check_grid(block,list(designs()))
        block[0]["gold"]="invalid"
        with self.assertRaises(ValueError):
            check_grid(block,list(designs()))


class Substitution(unittest.TestCase):
    def test_terminal_only(self):
        raw="Start at 3,3.\n✅ Answer: **2,4**"
        self.assertIsNone(terminal(raw,True))
        self.assertEqual(normalize(raw,True),8)
        self.assertIsNone(normalize(raw,False))
        self.assertIsNone(normalize("2,4\nunsure",True))
        self.assertIsNone(normalize("1,5 or 2,4",True))
        self.assertEqual(normalize("Final answer: (1,5)",True),4)
        self.assertIsNone(normalize("✅ Answer: 6,3",True))

    def test_readout(self):
        self.assertEqual(digit("Start at 3.\n✅ Answer: **7**",True),"7")
        self.assertIsNone(digit("3,4",True))
        self.assertIsNone(digit("7",False))
        self.assertIsNone(digit("13",True))
        self.assertIsNone(digit("4\nunknown",True))

    def test_new_paths(self):
        routes=list(long_layouts())
        self.assertEqual(len(set(tuple(r["moves"]) for r in routes)),32)
        for length in (5,6):
            items=[r for r in routes if len(r["moves"])==length]
            self.assertEqual(len(items),16)
            self.assertEqual(len({r["target"] for r in items}),12)
            for r in items:
                self.assertEqual(endpoint(5,r["moves"]),r["target"])
                self.assertNotEqual(r["target"],12)
                self.assertNotIn(r["new"],r["digits"])

    def test_only_wrong_corner(self):
        r=next(layouts())
        v=r["digits"][r["outer"]]
        d=dict(original=v,target=v,outer=r["new"],control=v)
        score=follow(r,d)
        self.assertEqual((score["outer"],score["pair"],score["robust"]),(1,0,0))

    def test_target_and_robust(self):
        r=next(layouts())
        v=r["digits"][r["target"]]
        d=dict(original=v,target=r["new"],outer=v,control=v)
        self.assertEqual(follow(r,d)["robust"],1)
        d["control"]=r["new"]
        self.assertEqual(follow(r,d)["robust"],0)
        self.assertEqual(follow(r,d)["pair"],1)

    def test_no_digit_in_prompt(self):
        for r in layouts():
            copy=deepcopy(r)
            copy.pop("digits")
            copy.pop("new")
            for c in ("route","size","start","both","coordinate"):
                self.assertEqual(prompt(copy,c),prompt(r,c))

    def test_plans(self):
        self.assertEqual(len(set(tuple(m) for _,m in paths())),32)
        for _,m in paths():
            k=endpoint(5,m)
            self.assertEqual(parse(f"{k//5+1}, {k%5+1}"),k)
        for bad in ("0,1","5,6","(2,2)","1 1","A","2,4,1","2,4."):
            self.assertIsNone(parse(bad))

    def test_tool_no_oracle_fallback(self):
        r=next(layouts())
        items=[dict(id=k,raw="invalid",image="") for k,_ in paths()]
        for method in ("center","planned","oracle"):
            for i,v in enumerate(("original","target")):
                items.append(dict(id=f"{method}-0-{v}",raw="",image="" if method=="planned" else str(i)*64))
        decode([r],items)
        items[-3]["image"]="9"*64
        with self.assertRaises(ValueError):
            decode([r],items)


if __name__=="__main__":
    unittest.main()
