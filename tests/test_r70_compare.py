"""Check that paired means and failures cannot be rescued by pooling cases."""
from unittest import TestCase
from research.round70 import compare, evidence


class Comparison(TestCase):
    def test_base_denominators(self):
        q = compare.compare(evidence.DEV[:2], 16)
        z = evidence.report(evidence.DEV[:2], 16)
        self.assertEqual(q["independent_bases"], 4)
        for name, info in q["comparisons"].items():
            for k, s in info["scenarios"].items():
                self.assertEqual(s["difference"], z["paired"][k][name])
                self.assertEqual(s["difference"]["n"], 32 if k == "all" else 4)
                self.assertEqual(len(s["descriptive_interval"]), 2)

    def test_tie_blocks_claim(self):
        t = {"tail5": .05, "harmed": 5}
        y = compare._decision(t, t, dict(mean=0, harmed=5, helped=5))
        self.assertFalse(y["strict_mean"])
        self.assertTrue(y["balance"])

    def test_repeated_bases_fail(self):
        with self.assertRaises(ValueError):
            compare.compare((1, 1))
