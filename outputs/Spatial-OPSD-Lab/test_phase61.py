import json
import unittest
from phase61_probe import DATA, measure, prompts


class CheckInterventions(unittest.TestCase):
    def test_prompt_transforms(self):
        count = 0
        for split in ("train", "dev"):
            for line in (DATA/(split+".jsonl")).read_text(encoding="utf-8").splitlines():
                sample = json.loads(line)
                q = prompts(sample)
                self.assertEqual(q["gray"], q["student"])
                self.assertEqual(q["teacher_gray"], q["teacher"])
                self.assertNotIn("Kinect", q["student"])
                first, second = q["student"].splitlines()[-3:-1]
                a, b = first[3:], second[3:]
                self.assertIn(f"\nA. {b}\nB. {a}\n",q["swap"])
                self.assertIn(f"\nA. {b}\nB. {a}\n",q["both"])
                self.assertIn(f"\nA. {b}\nB. {a}\n",q["student_swap"])
                evidence = q["teacher"].splitlines()[-2:]
                self.assertEqual(q["swap"].splitlines()[-2:],evidence)
                for name in ("both","lines"):
                    self.assertEqual(q[name].splitlines()[-2:],evidence[::-1])
                self.assertEqual(q["wrong"].splitlines()[-2:],
                                 [a+": "+evidence[1].split(": ")[1],b+": "+evidence[0].split(": ")[1]])
                count += 1
        self.assertEqual(count,160)

    def test_symmetry_and_ties(self):
        r={k+"_pa":.8 for k in ("student","teacher","swap","lines","both","teacher_gray")}
        r.update(wrong_pa=.1,gray_pa=.4)
        self.assertEqual(measure(r)["keep"],1)
        self.assertEqual(measure({k:1-v for k,v in r.items()})["keep"],1)
        self.assertEqual(measure(dict(r,wrong_pa=.9))["keep"],0)
        for pa in [.5,.45]:
            self.assertEqual(measure(dict(r,swap_pa=pa))["stable"],0)


if __name__=="__main__":
    unittest.main()
