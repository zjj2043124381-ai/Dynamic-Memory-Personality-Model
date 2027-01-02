import unittest
from research.round76 import verify as v


class Renewal(unittest.TestCase):
    def test_release(self):
        v.archive.check()
        g = v.renewal(v.archive.load("results"))
        v.archive.match("gates", g)
        self.assertFalse(g["joint"])
        self.assertEqual(g["tests"], {"coverage":True,"harm":False,"worst":False,"mean":False})

    def test_reject_subsampling(self):
        d = v.archive.load("results")
        d["long"]["counts"]["spend"]["people"] -= 1
        with self.assertRaises(ValueError):
            v.renewal(d)

    def test_unsafe_debit(self):
        d = v.archive.load("results")
        d["long"]["counts"]["renew"]["max_true_paid"] += 1
        with self.assertRaises(ValueError):
            v.renewal(d)
