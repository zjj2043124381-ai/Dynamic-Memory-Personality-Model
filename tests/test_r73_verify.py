import unittest
from research.round73 import verify as v


class Closed(unittest.TestCase):
    def test_cached_reconstruction(self):
        v.archive.check()
        x = v.archive.load("budget")
        self.assertTrue(v.meter.verify(x, v.REG, fresh=True))
        self.assertEqual(x["all_process_cost"], "BLOCKED")
        v.archive.match("results", x["report"])
        self.assertTrue(v.check(x["report"]))

    def test_broken(self):
        for name in ("retry", "crash_before", "crash_after", "rejected", "blocked_revision"):
            r = v.archive.load("results")
            r["operations"][name] -= 1
            with self.assertRaises(ValueError):
                v.check(r)

    def test_regression(self):
        r = v.archive.load("results")
        r["max_ticks"] += 1
        with self.assertRaises(ValueError):
            v.check(r)
