import unittest
from research.round74 import verify as v


class Optional(unittest.TestCase):
    def setUp(self):
        self.r = v.archive.load("results")

    def test_empty(self):
        v.archive.check()
        g = v.gates(self.r)
        v.archive.match("gates", g)
        self.assertFalse(g["joint"])
        self.assertFalse(g["panels"]["hidden_copy"]["tests"]["coverage"])
        self.assertTrue(g["panels"]["mixed"]["tests"]["net"])
        self.assertFalse(g["panels"]["mixed"]["controls"]["greedy"]["mean"])

    def test_overreport(self):
        self.r["panels"]["mixed"]["counts"]["primary"]["fee_only"] += 1
        with self.assertRaises(ValueError):
            v.gates(self.r)

    def test_inconsistent_charge(self):
        self.r["panels"]["mixed"]["vs_no_check"]["primary"]["mean"] -= .01
        with self.assertRaises(ValueError):
            v.gates(self.r)

    def test_paired_orders(self):
        self.r["panels"]["badge_shift"]["counts"]["veto"]["checks"] -= 1
        with self.assertRaises(ValueError):
            v.gates(self.r)
