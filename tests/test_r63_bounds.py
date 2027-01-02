"""Synthetic R63 allocation, missing-label and shift checks."""

from fractions import Fraction as F
import json
import unittest

from research.round63 import bounds as b


class BoundsTest(unittest.TestCase):
    def test_repair_counts_fee_and_signed_tail(self):
        self.assertEqual(b.repair((0, 1)), (17, 3, 90))
        self.assertEqual(b.repair((1, 2)), (18, 2, F(205, 2)))
        self.assertEqual(b.repair((2, 3), F(7, 10))[1], 3)
        with self.assertRaises(ValueError):
            b.repair((1, 1))

    def test_all_45_pairs_and_frontier(self):
        for a, best, harm, tail in [(1, 23, 2, 90), (F(7, 10), 13.7, 3, 103.5)]:
            trial = b.frontier(a)
            self.assertEqual((trial["pairs"], trial["joint"]), (45, 0))
            rows = trial["nondominated"]
            self.assertEqual([x["positions"] for x in rows], [[1, 2], [2, 3], [2, 5]])
            self.assertEqual(max(x["mean"] for x in rows), best)
            self.assertEqual(min(x["harm"] for x in rows), harm / 10)
            self.assertEqual(min(x["tail"] for x in rows), tail)
        self.assertEqual(b.frontier(1)["min_tail_after_mean_harm"], 102.5)
        self.assertIsNone(b.frontier(F(7, 10))["min_tail_after_mean_harm"])

    def test_joint_scale_threshold(self):
        # Without repairing position 1 the tail exceeds 80, and unless
        # position 1 is brought to zero there must be >=3 negatives.
        threshold = F(200 + 10, 90)
        self.assertEqual(b.scale_needed((0, 1)), threshold)
        self.assertFalse(any(b.passes(b.repair(p, threshold - F(1, 10**8)))
                             for p in b.PAIRS))
        self.assertTrue(b.passes(b.repair((0, 1), threshold)))
        self.assertTrue(all(b.scale_needed(p) is None for p in b.PAIRS if 0 not in p))

    def test_delayed_population(self):
        info = b.feedback()
        self.assertEqual(info["visible_difference"], 20.4)
        self.assertEqual(info["visible_overall"], -5)
        self.assertEqual(info["standardized"], [-6, -4])
        self.assertEqual(info["full"], dict(short=[-17.4, 22.6], long=[-27.6, 12.4],
                                           overall=[-22.5, 17.5],
                                           short_minus_long=[-29.8, 50.2]))

    def test_gap_sign_depends_on_delay(self):
        # Bias relative to the four observed cell means has coefficients
        # +.05, -.45, +.45, -.05 after equalizing population denominators.
        for d in (0, 1, 2, 3, 10):
            self.assertEqual(b.delay_bounds(d)["short_minus_long"], [-2 - d, -2 + d])
        self.assertEqual(b.delay_bounds(1000), b.delay_bounds())
        with self.assertRaises(ValueError):
            b.delay_bounds(-1)

    def test_school_aggregation_reversal(self):
        for name, pooled, equal, worst, root in [
                ("window", 58, -20, -150, F(131, 416)),
                ("logit", 43.25, -25 / 3, -80, F(189, 493))]:
            row = b.schools()["comparisons"][name]
            self.assertEqual((row["pooled"], row["equal"], row["worst"]),
                             (pooled, equal, worst))
            self.assertEqual(b.school_gain(name, root), 0)
            self.assertEqual(b.school_gain(name, F(1, 20)), pooled)
            self.assertGreater(b.school_gain(name, F(3145, 10000)), 0)
            self.assertLess(b.school_gain(name, root + F(1, 1000)), 0)
        with self.assertRaises(ValueError):
            b.school_gain("window", 2)

    def test_training_and_serving_do_not_cancel_by_averaging(self):
        self.assertEqual(b.budget("window")["min_k_by_pair"], [10, None, 10])
        self.assertEqual(b.budget("logit")["min_k_by_pair"], [3, 5, 5])
        for name in ("window", "logit"):
            for spec in (b.PRICES["candidate"], (20, (7, 8, 8)), (30, (7, 7, 8))):
                fit, unit = spec
                ref_fit, ref_unit = b.PRICES[name]
                direct = next((k for k in range(1, 101)
                               if all(fit + k * a <= ref_fit + k * r
                                      for a, r in zip(unit, ref_unit))), None)
                self.assertEqual(b.budget(name, spec)["min_k_all"], direct)

    def test_report_is_deterministic_and_unreleased(self):
        report = b.report()
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), b.report())
        self.assertEqual(report["repair"]["min_joint_multiplier"], "7/3")
        self.assertEqual((report["status"], report["release"]), ("PARTIAL", "BLOCKED"))
        self.assertTrue(report["synthetic"])
