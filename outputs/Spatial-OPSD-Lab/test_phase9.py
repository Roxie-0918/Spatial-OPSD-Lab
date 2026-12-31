"""Regression tests for offline evaluation of generated answers."""
import unittest
from phase9_report import assess, coords, inputs, summarize, trials, alignment, target, SEEDS, retention


class Evaluation(unittest.TestCase):
    def test_numeric(self):
        self.assertTrue(assess("count","10","10")[0])
        self.assertFalse(assess("count","10 or 11","10")[0])
        self.assertFalse(assess("route","A","1")[0])
        self.assertFalse(assess("readrow","34","034")[0])
        self.assertTrue(assess("readrow","034","034")[0])

    def test_coordinate_modes(self):
        self.assertEqual(assess("center","(0, 20, 400, 300)","200,160")[:3],(False,True,False))
        self.assertEqual(assess("center","(200, 260)","200,160")[:3],(True,True,True))
        self.assertFalse(assess("center","(200, 261)","200,160")[0])
        for s in ["(1,2,3,4","(30, 10, 3, 5)","(-1, 20)","(1,1001)"]:
            self.assertIsNone(coords(s)[0])

    def test_name_rule(self):
        self.assertEqual(assess("name","Woman.","person")[:2],(False,True))
        self.assertFalse(assess("name","person or dog","person")[1])

    def test_frozen_pilot(self):
        data,_ = inputs()
        result,items = summarize(data)
        self.assertEqual(len(items),2152)
        self.assertEqual(result["count"]["base"]["unique_questions"],488)
        self.assertEqual(result["route"]["base"]["both"],9)
        self.assertEqual(result["locate"]["base"]["correct"],78)
        self.assertEqual(result["center"]["base"]["diagnostic"],72)
        self.assertEqual(result["center"]["base"]["correct"],2)

    def test_repeats(self):
        stats,records,_ = trials()
        self.assertEqual([stats[s]["route"]["base"]["both"] for s in SEEDS],[21]*3)
        self.assertEqual(stats["913"]["route"]["new_lora"]["both"],46)
        self.assertEqual(stats["916"]["route"]["new_lora"]["both"],47)
        order,rows = alignment(records)
        self.assertEqual(len(rows),640)
        self.assertEqual(target("右→上"),2)
        self.assertEqual(order["913"]["paths"]["右→上"]["top_left"],20)

    def test_retention(self):
        scores = retention(inputs()[0])
        for s in SEEDS:
            v = scores[s]
            self.assertEqual(v["n"],491)
            self.assertEqual(v["correct"]-407,len(v["change"]["gained"])-len(v["change"]["lost"]))


if __name__=="__main__":
    unittest.main()
