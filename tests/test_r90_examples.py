"""Regression checks, including direct counts on the small finite sets."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import unittest

from research.round90 import examples as x


class KnownCases(unittest.TestCase):
    def test_probability_scale_nonidentification(self):
        h = x.histories()
        self.assertEqual(h["counts"], [F(1, 4)]*2)
        self.assertEqual(h["ordered"], [F(1, 16)]*2)
        self.assertEqual(h["forecasts"][0][:2], h["forecasts"][1][:2])
        self.assertEqual(h["reset"], [F(".2"), F(".5")])

    def test_absolute_and_relative_risk(self):
        r = x.histories()["candidates"]
        self.assertEqual(r["7/10"]["losses"], [F(".29"), F(".13")])
        self.assertEqual(r["7/10"]["bayes_mean"], F(".21"))
        self.assertEqual(r["7/10"]["max_regret"], F(".04"))
        self.assertEqual(r["1/2"]["max_regret"], F(".16"))
        self.assertEqual(r["1/2"]["worst"], F(".25"))
        self.assertEqual(r["9/10"]["worst"], F(".41"))

    def test_school_match_and_eligibility(self):
        r = x.roster()
        self.assertEqual(r["legal"], [F(1, 9), F(4, 9)])
        self.assertEqual(r["wrong_school"], r["legal"][::-1])
        self.assertEqual(r["self_included"], [F(1, 4)]*2)
        self.assertEqual(r["leaked_late"], [[F(1, 4)]*2, [F(1, 16), F(9, 16)]])
        self.assertEqual(r["mean_bounds"], [0, 1])
        self.assertEqual(r["future_subsets"], 49)
        # Independent losses in 1/36 units by non-empty subsets, tie at 20/72.
        totals = [a+b for a, b in product((0, 0, 0, 4, 9, 9, 36),
                                          (0, 9, 9, 16, 36, 36, 36))]
        self.assertEqual(r["better_tie_worse"], [21, 1, 27])
        self.assertEqual(r["better_tie_worse"],
                         [sum(t < 20 for t in totals), totals.count(20), sum(t > 20 for t in totals)])

    def test_school_signs_not_per_cell(self):
        t = x.school_tails()
        self.assertEqual(t["observed"], [-1, 2, 3, 3])
        self.assertEqual(t["cutoffs"], [4, 3, 3, 4])
        self.assertEqual(t["upper"], [1, F(3, 4), F(1, 2), F(7, 8)])
        self.assertEqual(t["lower_a"], F(1, 16))
        for h in t["counts"]:
            self.assertEqual(sum(h.values()), 16)
        self.assertEqual(t["counts"][-1], {1: 1, 2: 1, 3: 6, 4: 8})

    def test_common_max_via_independent_interval_count(self):
        for last in (3, 5):
            t = x.school_tails(last)
            expected = Counter()
            # Possible row maxima for +/- orientations of each entire row.
            for values in product((-2, 4), (-1, 3), (1, 2), (last, 1)):
                expected[max(values)] += 1
            self.assertEqual(t["counts"][-1], dict(expected))
        self.assertEqual(x.school_tails(5)["cutoffs"], [4, 3, 5, 5])

    def test_budget_and_lost_opportunity(self):
        g = x.gates()
        self.assertEqual(g["choice"], {"uniform": "HH", "layered": "HL"})
        self.assertEqual(g["fixed"]["HH"]["wrong_only"], [F("4.8")]*2)
        self.assertEqual(g["fixed"]["HH"]["with_miss"], [F("5.8")]*2)
        self.assertEqual(g["fixed"]["HL"]["with_miss"], [F(".8"), F("10.8")])
        self.assertEqual(g["fixed"]["LH"]["with_miss"], [F("10.8"), F(".8")])
        self.assertEqual(g["abstain_with_miss"], F("2.4"))
        self.assertEqual(g["buy_six"], 1)

    def test_current_authority_and_tombstones(self):
        r = x.revoke()
        self.assertEqual(r["allowed"]["safe"], dict(cost=8, retrieved=True, stale=0, forbidden=0))
        self.assertEqual(r["revoked"]["safe"], dict(cost=1, retrieved=False, stale=0, forbidden=0))
        for path, charge in (("direct", 1), ("old_chain", 3)):
            self.assertEqual(r["allowed"][path]["cost"], charge)
            self.assertEqual(r["allowed"][path]["stale"], 2)
            self.assertEqual(r["revoked"][path]["forbidden"], 10)
        self.assertEqual(r["old_at_13"], dict(maximum=False, each=False))
        for k in ("mixed_at_13", "mixed_at_14"):
            self.assertEqual(r[k], dict(maximum=True, each=False))

    def test_json_preserves_fraction(self):
        self.assertEqual(x.report()["tails"]["lower_a"], "1/16")
