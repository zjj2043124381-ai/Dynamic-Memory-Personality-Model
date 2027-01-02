import unittest
from research.round79 import verify


class FailureConditions(unittest.TestCase):
    def test_marginal_versus_paired(self):
        x = verify.archive.load("results")
        checks = verify.gates(x)
        self.assertTrue(checks["tests"]["first_stop"]["positive_lower"])
        self.assertFalse(checks["tests"]["first_stop"]["paired_tail"])
        self.assertFalse(checks["joint"])
        x["paired"]["q"]["n"] -= 1
        with self.assertRaises(ValueError):
            verify.gates(x)

    def test_no_development_seed_mix(self):
        x = verify.archive.load("results")
        x["seeds"][1] -= 20
        with self.assertRaises(ValueError):
            verify.gates(x)
