import unittest
from research.round71 import verify as v


class Pinned(unittest.TestCase):
    def test_probability_counts(self):
        v.archive.check()
        data = v.archive.load("results")
        self.assertTrue(data["implementation_pass"])
        self.assertFalse(data["joint"])
        self.assertEqual(sum(sum(p["checks"].values()) for p in data["panels"].values()), 2136312)
        for row in data["panels"].values():
            self.assertEqual(row["means"]["reserve"], row["means"]["legacy"])
            self.assertFalse(row["cost_pass"]["logit"])
            self.assertFalse(row["prior_joint"])

    def test_broken_counter(self):
        for case in v.archive.load("refresh")["cases"].values():
            stress = case["reserve_stress"]
            self.assertEqual(stress["indexed"]["over"], 0)
            self.assertGreater(stress["backfill"]["resurrected"], 0)
            self.assertGreater(stress["stale"]["over"], stress["stale"]["logged_over"])

    def test_moved_receipt(self):
        a = v.archive.load("results")
        a["implementation_pass"] = False
        with self.assertRaises(ValueError):
            v.archive.match("results", a)
