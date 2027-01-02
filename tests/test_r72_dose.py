"""Development-only synthetic checks of the matched-flip diagnostic."""
from collections import Counter
from itertools import combinations
from statistics import fmean
import unittest

from research.round72 import dose, timing as t


class DoseTests(unittest.TestCase):
    def test_exact_stratification(self):
        # 4 live slots, 3 eligible nulls and 17 noneligible nulls.
        # Every resample buys two in each stratum.
        g = [625, -625, 625, 625]+[0]*20
        f = [j < 7 for j in range(24)]
        buy = [j in (0, 2, 4, 6, 9, 10) for j in range(24)]
        row, law = dose.breakdown(g, f, buy)
        histogram = Counter(sum(g[i] for i in a+b+c)-1250 for a in combinations(range(4), 2)
                            for b in combinations(range(4, 7), 2) for c in combinations(range(7, 24), 2))
        self.assertEqual(law, {x: v/sum(histogram.values()) for x, v in histogram.items()})
        self.assertEqual((row["possible"], row["moved"], row["informative"]), (4, 2, 1))
        self.assertAlmostEqual(row["timing"], -fmean(histogram.elements())/24)
        self.assertAlmostEqual(sum(row[k] for k in ("support", "dose", "timing")), row["total"])

    def test_pure_fee_and_spoilage(self):
        buy = [i < 6 for i in range(24)]
        for gains, expected in [((), (1, 1, 0)), ((625, -625), (1, 0, 0)),
                                ((-625,), (0, 0, 1)), ((625,), (0, 0, 0))]:
            g = list(gains)+[0]*(24-len(gains))
            result, law = dose.breakdown(g, list(map(bool, g)), buy)
            self.assertEqual(tuple(result[k] for k in ("fee_only", "fee_without_change", "hurt_before_fee")),
                             expected)
            self.assertEqual(law, {0: 1.})
            self.assertEqual(result["informative"], 0)

    def test_distribution_not_tail_of_means(self):
        out = dose._mixture({-625: 1.95, 625: .05}, 2)
        self.assertEqual(out["expected_harmed"], .05)
        self.assertAlmostEqual(out["mixture_tail5"], 0.)

    def test_guards(self):
        for bad in [(72003,), (72004, 72004), (), (-1,)]:
            with self.assertRaises(ValueError):
                dose.report(bad)
        for g, f, use in [([625]*24, [False]*24, [i < 6 for i in range(24)]),
                          ([1]*24, [True]*24, [i < 6 for i in range(24)]),
                          ([0]*24, [True]*24, [i < 5 for i in range(24)]),
                          ([0]*24, [True]*24, [1]*6+[0]*18)]:
            with self.assertRaises(ValueError):
                dose.breakdown(g, f, use)

    def test_small_panel(self):
        d = dose.report((72004,), people=16)["panels"]["mixed"]
        t0 = t.report((72004,), people=16)["panels"]["mixed"]
        for arm in ("current", "history"):
            n = d[arm]["counts"]
            self.assertEqual(n["hurt_with_fee"], t0["versus_no_check"][arm]["harmed"])
            self.assertEqual(n["moved"], t0["spend"][arm]["fixed"]+t0["spend"][arm]["spoiled"])
            self.assertGreaterEqual(n["hurt_with_fee"], d["unavoidable_net_harm_at_quota"])
        g = d["history"]["gain_over_uniform"]
        self.assertAlmostEqual(g["dose"]+g["timing"], t0["gain_over_uniform_expectation"]["within_support"])
        self.assertAlmostEqual(g["total"], t0["gain_over_uniform_expectation"]["total"])
