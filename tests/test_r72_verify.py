import unittest
from research.round72 import verify as v


class Quotas(unittest.TestCase):
    def setUp(self):
        self.x = v.archive.load("results")
        self.d = v.archive.load("dose")

    def test_failure(self):
        v.archive.check()
        g = v.gates(self.x, self.d)
        v.archive.match("gates", g)
        self.assertFalse(g["joint"])
        self.assertTrue(all(not p["timing"] for p in g["panels"].values()))

    def test_fixed_quota(self):
        self.x["panels"]["mixed"]["spend"]["current"]["orders"] -= 1
        with self.assertRaises(ValueError):
            v.gates(self.x, self.d)

    def test_dose_not_order(self):
        self.d["panels"]["delay_shift"]["history"]["counts"]["moved"] += 1
        with self.assertRaises(ValueError):
            v.gates(self.x, self.d)

    def test_fee_class(self):
        self.d["panels"]["hidden_copy"]["current"]["counts"]["fee_only"] += 1
        with self.assertRaises(ValueError):
            v.gates(self.x, self.d)

    def test_arm_swap(self):
        self.d["seeds"].reverse()
        with self.assertRaises(ValueError):
            v.gates(self.x, self.d)
