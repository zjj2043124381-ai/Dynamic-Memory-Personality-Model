"""R60 repeatability and post hoc comparisons, no student files needed."""
from hashlib import sha256
import json
import unittest

from research.round60 import evaluate, frontier, source, verify


class Release(unittest.TestCase):
    def test_locks(self):
        verify.check_sources()
        self.assertIn(verify.FIT,(verify.HERE/"MODEL_LOCK.md").read_text(encoding="utf8"))
        self.assertFalse((verify.HERE/"lock.json").exists())
        for filename,expected in verify.BILLS.items():
            body = (verify.HERE/filename).read_bytes().replace(b"\r\n",b"\n")
            self.assertEqual(sha256(body).hexdigest(),expected)

    def test_geometry(self):
        self.assertTrue(evaluate.impossible((.05,.5,.96)))
        self.assertTrue(evaluate.impossible((.49,.50,.51)))
        self.assertFalse(evaluate.impossible((.494,.50,.506)))
        self.assertFalse(evaluate.impossible((.75,)*3))

    def test_private_selection_before_decoding(self):
        school = next(n for n in range(1,1000) if source.split(n)=="test")
        row = b"12345678"+f"{school:04d}".encode()*9+b" 1"*9+b"invalid!"*9
        self.assertEqual(source.parse([row],"dev"),[])
        with self.assertRaises(ValueError):
            source.parse([row],"test")

    def test_rates_and_severity_are_distinct(self):
        model = dict(first={"4:0:0":[-.02,20]})
        c = (1,.3,.3,.3,.3,.5,0.,0.)
        q = frontier.choices(c,.8,model)
        self.assertAlmostEqual(q["learned"],.798)
        self.assertAlmostEqual(q["majority"],.802)
        self.assertTrue(all(abs(abs(p-.8)-.002)<1e-14 for p in q.values()))
        x = frontier.describe([(1,.2,0)]*20+[(2,.5,1)])
        self.assertAlmostEqual(x["paired_tail"],(.5+.05*.2)/1.05)
        self.assertAlmostEqual(x["school_equal_gain"],-.35)

    def test_fixed_first_coverage(self):
        def read(k):
            return json.loads((verify.HERE/(k+".json")).read_bytes())["panels"]
        f,r = read("frontier"),read("results")
        for tag,table in f.items():
            group = r[tag]
            self.assertTrue(all(z["reached"]==group["counts"]["reached"] for z in table.values()))
            expected = -group["arms"]["one_step"]["vs_base"]["gap"]
            self.assertAlmostEqual(table["learned"]["mean_gain"]*table["learned"]["reached"]/
                                   group["people"],expected,places=12)
