"""Arithmetic, failure and denominator checks for R65 synthetic fixtures."""

import json
from math import comb
import unittest

from research.round65 import cases as c


class CaseTests(unittest.TestCase):
    def test_fixed_observed_law_allows_opposite_unseen_rates(self):
        row = c.drift()
        self.assertEqual(row["probability_additive"], .8)
        self.assertAlmostEqual(row["logit_additive"], 27/35)
        self.assertEqual(row["unrestricted_by"], [0, 1])
        self.assertEqual(row["expected_brier_at_q"], [.16, .52])
        self.assertLess(.25, row["expected_brier_at_q"][1])

    def test_two_additive_worlds_can_share_one_realization(self):
        row = c.drift()
        for prob, p in zip(row["count_probability"], (.4, .6)):
            self.assertAlmostEqual(prob, (comb(10, 4) * p**4 * (1-p)**6)**3)
            self.assertGreater(prob, 0)
        self.assertGreater(*row["count_probability"])
        self.assertAlmostEqual(row["plug_in_se"]**2, .072)

    def test_leakage_audit_in_both_versions(self):
        cold = c.cold_start()
        self.assertEqual(cold["available"], [True, True, False, False])
        for name, means in (("minus", [.16625, .26, .3225]),
                            ("plus_initial", [.16625, .26, .0725]),
                            ("plus_revised", [.41625, .26, .3225])):
            w = cold["worlds"][name]
            self.assertEqual([w[a]["mean"] for a in ("legal", "neutral", "leak")], means)
            self.assertEqual(w["legal"]["paid"][2:], [.26, .26])
            self.assertEqual(w["legal"]["worst"], .5725 if name == "plus_revised" else .26)
            self.assertEqual(len(w["leak"]["paid"]), 4)

    def test_forecast_error_is_distinct_from_source_violation(self):
        r = c.retrieval()
        for name, n, right, brier, gain in (("strict", 4, 3, .19, .20),
                                            ("context", 6, 4, .24, 0),
                                            ("wide", 8, 4, .34, -.80)):
            s = r[name]
            self.assertEqual((s["adopted"], s["correct"], s["brier"]), (n, right, brier))
            self.assertEqual((s["net"], s["net_per_query"]), (gain, gain/8))
        self.assertEqual(r["strict"]["misuse_if_neighbors_forbidden"], 0)
        self.assertEqual(r["wide"]["misuse_if_neighbors_allowed"], 2)
        self.assertEqual(r["wide"]["misuse_if_neighbors_forbidden"], 4)

    def test_two_paid_checks_including_rejections(self):
        v = c.check_value()
        self.assertEqual(v, dict(net=.04, tie_vs_reject=.05, tie_vs_unchecked=.15))
        self.assertEqual(c.check_value(.05)["net"], 0)
        self.assertEqual(c.check_value(.15)["net"], -.2)
        self.assertLess(c.check_value(.051)["net"], 0)
        self.assertEqual(c.check_value(.03, 1, 1)["net"], -.26)
        self.assertEqual(c.check_value(.03, 0, 0)["net"], -.06)
        for args in [(-.1,), (0, 1.1), (0, 1, -.1)]:
            with self.assertRaises(ValueError):
                c.check_value(*args)

    def test_hidden_cache_and_partial_closure(self):
        rows = c.withdrawal()
        self.assertEqual(rows["old"], [7, 8, 7.5])
        self.assertEqual(rows["target"], [2, 3, 2.5])
        s = rows["scenarios"]
        for name, n, loss in (("parent_only", 3, 15), ("closure", 0, 7.5),
                              ("replay", 0, 0), ("missing_first", 2, 12),
                              ("hidden_copy", 1, 12.5)):
            self.assertEqual((s[name]["residual"], s[name]["loss"]), (n, loss))
        self.assertEqual(s["missing_first"]["readable_loss"], 10)
        self.assertEqual(s["hidden_copy"]["readable_loss"], 5)
        self.assertEqual(s["hidden_copy"]["outputs"], 4)

    def test_storage_charge_and_non_substitutable_gates(self):
        r = c.lifecycle()
        self.assertEqual([r[k]["total"] for k in "AB"], [4497.6, 2869.6])
        self.assertEqual([r[k]["low_demand"] for k in "AB"], [897.6, 1069.6])
        for k in "AB":
            self.assertFalse(r[k]["memory_ok"] and r[k]["delay_ok"])
        self.assertEqual(r["tie_queries"], 186000)
        self.assertAlmostEqual(r["tie_price"], 1700/360)

    def test_report_is_synthetic_and_finite(self):
        result = json.loads(json.dumps(c.report(), allow_nan=False))
        self.assertTrue(result["synthetic"] and result["exploratory"])
        self.assertEqual((result["status"], result["release"]), ("PARTIAL", "BLOCKED"))
