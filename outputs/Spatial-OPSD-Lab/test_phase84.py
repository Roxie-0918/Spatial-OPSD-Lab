"""CPU-only scoring checks for the nyu-0036 diagnostic."""
import unittest
from pathlib import Path
from xml.etree import ElementTree

from phase84_report import MODES, decode, normalized, plot, long_plot, summarize, timeline

ROOT=Path(__file__).resolve().parent/"runs/phase84-01"


class TestOneScene(unittest.TestCase):
    def test_order_mapping_and_invalid_text(self):
        self.assertEqual(decode("original","B. table",True),"table")
        self.assertEqual(decode("swapped","B",True),"door")
        self.assertEqual(decode("swapped","A. table",True),"table")
        self.assertEqual(decode("swapped","B. table",True),"invalid")
        self.assertEqual(decode("original","A",False),"invalid")

    def test_ab_normalization(self):
        row={"p_A":.2, "p_B":.6}
        self.assertAlmostEqual(normalized(row,"p_","B"),.75)
        self.assertAlmostEqual(normalized(row,"p_","A"),.25)
        with self.assertRaises(ValueError):
            normalized({"p_A":0,"p_B":0},"p_","B")

    def test_full_generation_vs_tie(self):
        curves={m:timeline(ROOT,m)[1] for m in MODES}
        self.assertEqual(summarize(curves["single"])["original_correct"]["first"],40)
        swapped=summarize(curves["swapped"])
        self.assertEqual(swapped["swapped_correct"]["first"],28)
        self.assertEqual(swapped["swapped_strict"]["first"],35)
        self.assertEqual(sum(r["both"] for rows in curves.values() for r in rows),0)
        ElementTree.fromstring(plot(curves))

    def test_long_run(self):
        rows=timeline(ROOT,"long")[1]
        self.assertEqual(rows[:65],timeline(ROOT,"paired")[1])
        s=summarize(rows)["both_strict"]
        self.assertEqual((s["first"],s["through_end_from"]),(102,111))
        self.assertEqual(sum(r["both_strict"] for r in rows[111:]),82)
        ElementTree.fromstring(long_plot(rows))


if __name__=="__main__":
    unittest.main()
