import json
import unittest

from phase64_probe import DATA, LETTER, NAME, questions
from phase64_report import decode, score, summary, compare


def response(text):
    return {"text":text, "eos":True}


class TestPhase64(unittest.TestCase):
    def test_all_prompts(self):
        samples = [json.loads(s) for s in (DATA/"train.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(samples),128)
        for sample in samples:
            a = questions(sample,"letter")
            b = questions(sample,"name")
            c = questions(sample,"plain")
            for k in a:
                self.assertEqual(a[k].replace(LETTER,NAME),b[k])
                self.assertEqual(b[k].replace("\nA. ","\n- ").replace("\nB. ","\n- "),c[k])
            for group in (a,b,c):
                for sk,tk in (("student","teacher"),("student_swap","both")):
                    self.assertNotIn("Kinect",group[sk])
                    self.assertTrue(group[tk].startswith(group[sk]+"\n\nKinect"))
                self.assertEqual(group["teacher"].splitlines()[-2:][::-1],group["both"].splitlines()[-2:])
            self.assertEqual(c["student"].splitlines()[1:3][::-1],c["student_swap"].splitlines()[1:3])

    def test_decoding(self):
        opts = ["chair","sofa"]
        for raw,mode,obj,strict in (("B","letter","sofa",True),("B","plain","",False),
                                  ("B. sofa","name","sofa",False),("B. chair","name","",False),
                                  ("Sofa","plain","sofa",True),("sofa or chair","plain","",False)):
            self.assertEqual(decode(response(raw),opts,mode),(obj,strict))
        self.assertEqual(decode(dict(text="sofa",eos=False),opts,"plain"),("",False))

    def test_pair_scoring(self):
        meta = dict(options=[dict(name="chair"),dict(name="sofa")],answer="B")
        def pair(x,y,cosine):
            data = dict(cosine=cosine)
            for k,letter in (("orig",x),("swap",y)):
                data[k] = dict(student=response(letter),teacher=response(letter),kl=.1,norm=1)
            return score(dict(id="test",letter=data),meta,"letter")
        a,b = pair("B","B",-.1),pair("B","A",.1)
        self.assertEqual(a["student_consistent"],0)
        self.assertEqual(summary([a,b])["student"]["both"],1)
        self.assertEqual(compare([a],[b])["resolved"],1)
        self.assertEqual(compare([a],[b])["gained"],1)
        self.assertEqual(summary([pair("A","B",None)])["defined"],0)


if __name__ == "__main__":
    unittest.main()
