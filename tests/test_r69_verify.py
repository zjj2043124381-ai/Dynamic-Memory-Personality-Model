"""R69 release guards. No private material."""
import unittest
from research.round69 import verify as v


class Evidence(unittest.TestCase):
    def setUp(self):
        self.parts = (v.load("results"), v.load("audit"), v.load("budget"))

    def test_registered(self):
        v.check()
        result = v.assess(*self.parts)
        self.assertEqual(v.load("gates"), result)
        self.assertFalse(result["joint"])
        for row in result["panels"].values():
            self.assertTrue(row["full_aba"] and row["scan_cost"])
            self.assertFalse(row["zero_substitutions"])
            self.assertFalse(row["controls"]["frequency"]["tests"]["harm"])
            self.assertFalse(row["joint"])

    def test_missing_load(self):
        del self.parts[1]["panels"]["256"]
        with self.assertRaises(ValueError):
            v.assess(*self.parts)

    def test_swapped_ownership(self):
        self.parts[1]["panels"]["2048"]["three"]["answered_unrequested"] = 0
        with self.assertRaises(ValueError):
            v.assess(*self.parts)

    def test_false_equal_tail(self):
        self.parts[0]["panels"]["0"]["scan"]["excess_tail5"] = 0
        with self.assertRaises(ValueError):
            v.assess(*self.parts)

    def test_missing_control(self):
        del self.parts[0]["panels"]["0"]["one"]
        with self.assertRaises(ValueError):
            v.assess(*self.parts)
