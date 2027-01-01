"""R50 synthetic examples. No individual data required."""
import json
from math import sqrt
import unittest

from research.round50.diagnostic import summarize


class DiagnosticTests(unittest.TestCase):
    def test_random_orientation_is_not_the_loss_of_the_center(self):
        r = summarize([.5]*2, [.6, .4], [.4, .6], [.6, .5], [.8, .4], [1, 1])
        self.assertAlmostEqual(r["l1"], .1)
        self.assertAlmostEqual(r["chosen_squared"], .005)
        self.assertAlmostEqual(r["arms"]["coin"]["mean"], .26)
        self.assertAlmostEqual(r["arms"]["coin"]["excess"], r["squared"])
        self.assertAlmostEqual(r["arms"]["chosen_reverse"]["excess"], .055)
        self.assertAlmostEqual(r["gain"], .045)
        self.assertAlmostEqual(r["avoided"], .055)
        self.assertAlmostEqual(r["net"], .045-.000025/2)
        self.assertEqual((r["active"], r["abstained"]), (1, 1))
        self.assertAlmostEqual(r["rare"]["offers"]["predicted"], .3)
        self.assertAlmostEqual(r["rare"]["offers"]["brier"], (.2**2 + .6**2)/2)
        self.assertAlmostEqual(r["rare"]["offers"]["expected_harm"], .033)
        self.assertEqual(r["warning"]["lift"], 2.)

    def test_zero_opportunities_no_actions_and_no_severe_event(self):
        r = summarize([.4], [.4], [.4], [.4], [.1], [0])
        self.assertEqual(r["opportunities"], 0)
        self.assertIsNone(r["uptake"])
        self.assertIsNone(r["rare"]["offers"]["rate"])
        self.assertEqual(r["net"], 0)
        r = summarize([.5]*2, [.51]*2, [.49]*2, [.5]*2, [.4]*2, [1, 0])
        self.assertIsNone(r["rare"]["active"]["brier"])
        self.assertIsNone(r["warning"]["lift"])
        self.assertAlmostEqual(r["missed"], .0099/2)
        self.assertAlmostEqual(r["avoided"], .0101/2)
        r = summarize([.5]*2, [.501]*2, [.499]*2, [.501, .5], [.2]*2, [1, 0])
        self.assertIsNone(r["warning"]["ranked_lift"])
        self.assertEqual(r["rare"]["offers"]["expected_harm"], 0.)
        self.assertGreater(r["rare"]["offers"]["expected_positive_part"], 0.)
        json.dumps(r, allow_nan=False)

    def test_warning_ties_and_rare_threshold(self):
        # .21^2 - .19^2 = .008. Same risk for all, one observed event.
        r = summarize([.19]*4, [.21]*4, [.17]*4, [.19, .21, .21, .21], [.5]*4, [0, 1, 1, 1])
        self.assertEqual(r["rare"]["offers"]["count"], 1)
        self.assertAlmostEqual(r["rare"]["offers"]["harm"], .002)
        self.assertEqual(r["warning"]["lift"], 4.)
        self.assertEqual(r["warning"]["ranked_hits"], .25)
        self.assertEqual(r["warning"]["ranked_lift"], 1.)

    def test_rare_harm_breaks_tail_despite_better_mean(self):
        r = summarize([.5]*30, [.51]*30, [.49]*30, [.51]*30, [.9]*30, [0]+[1]*29)
        self.assertLess(r["arms"]["chosen"]["excess"], 0.)
        self.assertAlmostEqual(r["arms"]["chosen"]["paired_tail"], (.0101-.0099/2)/1.5)
        self.assertEqual(r["rare"]["active"]["count"], 1)
        self.assertAlmostEqual(r["arms"]["chosen"]["worst_excess"], .0101)

    def test_reject_misalignment_and_non_symmetric_or_unknown_decisions(self):
        for args in (([],)*6, ([.5], [.6], [.4], [.4], [.5], [0]),
                     ([.5], [.6], [.49], [.6], [.5], [0]),
                     ([.5], [.6], [.4], [.6], [float("nan")], [0]),
                     ([.5], [.6], [.4], [.6], [.4], [2]),
                     ([.5], [.6], [.4], [.6], [], [1])):
            with self.assertRaises(ValueError):
                summarize(*args)

    def test_threshold_tolerance_and_direction_burden(self):
        # Same mass and squared dose, opposite predictive directions.
        a = summarize([.5]*2, [.51,.49], [.49,.51], [.51,.49], [.9,.1], [1,0])
        b = summarize([.5]*2, [.49,.51], [.51,.49], [.49,.51], [.9,.1], [1,0])
        for key in ("l1", "squared", "chosen_l1", "chosen_squared"):
            self.assertEqual(a[key], b[key])
        self.assertAlmostEqual(a["arms"]["chosen"]["excess"], -.0099)
        self.assertAlmostEqual(b["arms"]["chosen"]["excess"], .0101)
        self.assertEqual(a["rare"]["offers"]["count"], 0)
        self.assertAlmostEqual(b["rare"]["offers"]["expected_harm"], .9*.0101)
        d = [sqrt(.19**2+.008-t) - .19 for t in (5e-15, 2e-14)]
        p = [.19+v for v in d]
        r = summarize([.19]*2, p, [.19-v for v in d], p, [.4]*2, [0,0])
        self.assertEqual(r["rare"]["offers"]["count"], 1)
