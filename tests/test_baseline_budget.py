"""Tests for matched baseline budget ledgers."""
import unittest

from dmpm.baseline_budget import BASELINES, BudgetLedger, validate_ledgers


class BaselineBudgetTests(unittest.TestCase):
    def rows(self):
        return tuple(BudgetLedger(
            name=name, read=2, verification=1, write=1, recovery=1,
            tuning=3, runtime=0.5, seed=index, split_manifest_hash="m"
        ) for index, name in enumerate(BASELINES))

    def test_four_arms_and_equal_budget(self):
        validate_ledgers(self.rows())

    def test_budget_mismatch_is_rejected(self):
        rows = list(self.rows())
        rows[0] = BudgetLedger("full_read", 3, 1, 1, 1, 3, .5, 0, "m")
        with self.assertRaises(ValueError):
            validate_ledgers(tuple(rows))

    def test_seed_or_split_overlap_is_rejected(self):
        rows = list(self.rows())
        rows[1] = BudgetLedger("dynamic_q", 2, 1, 1, 1, 3, .5, 0, "other")
        with self.assertRaises(ValueError):
            validate_ledgers(tuple(rows))


if __name__ == "__main__":
    unittest.main()
