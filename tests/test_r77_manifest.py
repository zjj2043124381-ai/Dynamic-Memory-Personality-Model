import unittest

from research.round77 import verify as v


class ProcessDenominators(unittest.TestCase):
    def test_no_substitution(self):
        report = v.archive.load("results")
        bill = v.archive.load("budget")
        for change in ({"profiles": 1}, {"loads": [128]}, {"trials": 1}, {"seeds": [77001]}):
            with self.assertRaises(ValueError):
                v.validate(report, dict(bill, **change))

    def test_cached_hashes(self):
        v.archive.check()
        self.assertFalse(v.archive.load("budget")["strict_process_cost"])
        self.assertEqual(v.archive.load("results")["panel"]["staged_minus"]["scan"]["worst"], 0)
