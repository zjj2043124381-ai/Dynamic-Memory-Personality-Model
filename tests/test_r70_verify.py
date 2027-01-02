"""R70 accounting checks."""
import unittest
from research.round70 import verify as v


class Evidence(unittest.TestCase):
    def setUp(self):
        self.parts = (v.load("results"), v.load("comparisons"), v.load("oracle"))

    def test_registered(self):
        v.check()
        self.assertTrue(v.crosscheck(*self.parts))
        for d in self.parts[1]["comparisons"].values():
            self.assertFalse(d["universal"])
            self.assertTrue(d["scenarios"]["all"]["passes"])

    def test_counting_paired_worlds_as_people(self):
        self.parts[1]["independent_bases"] *= 8
        with self.assertRaises(ValueError):
            v.crosscheck(*self.parts)

    def test_missing_negative(self):
        del self.parts[1]["comparisons"]["verified-joint"]["scenarios"]["inverted"]
        with self.assertRaises(ValueError):
            v.crosscheck(*self.parts)

    def test_analytic_substitution(self):
        self.parts[2]["cells"]["strong_copy"]["paired"]["joint-votes"] = 0.1
        with self.assertRaises(ValueError):
            v.crosscheck(*self.parts)

    def test_false_generalization(self):
        self.parts[1]["comparisons"]["verified-joint"]["universal"] = True
        with self.assertRaises(ValueError):
            v.crosscheck(*self.parts)
