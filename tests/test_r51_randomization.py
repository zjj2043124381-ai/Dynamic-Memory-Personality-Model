"""R51 randomization tests use synthetic probability panels only."""
from itertools import combinations, product
import json
from statistics import fmean, pvariance
import unittest

from research.round51.randomization import audit


class QuotaTests(unittest.TestCase):
    def test_exhaustive_unequal_batches_including_zero_quota(self):
        # Enumerate all 28 * 5 allocations, not all 16 choose 3 subsets.
        groups = [0]*8+[1]*5+[2]*3
        b = [.8, .7, .1, .9]*4
        p = [v + (-.005 if j % 3 else .005) for j, v in enumerate(b)]
        y = [0, 1, 0, 0]*4
        rosters = [a+c for a, c in product(combinations(range(8), 2),
                                             combinations(range(8, 13), 1))]
        def pick(ids):
            return [u if j in ids else v for j, (u, v) in enumerate(zip(p, b))]

        observed = audit(b, p, pick(rosters[0]), y, groups)
        self.assertEqual((observed["quota"], observed["zero_quota_people"]), (3, 3))
        self.assertAlmostEqual(observed["fee_per_person"], .000025*3/16)
        means, counts = [], []
        for ids in rosters:
            v = pick(ids)
            means.append(fmean((f-t)**2 for f, t in zip(v, y)))
            counts.append(sum((f-t)**2-(g-t)**2 >= .008-1e-14 for f, g, t in zip(v, b, y)))
        r = observed["uniform"]
        self.assertAlmostEqual(r["mean"], fmean(means))
        self.assertAlmostEqual(r["variance"], pvariance(means))
        self.assertAlmostEqual(r["severe"], fmean(counts))
        self.assertAlmostEqual(r["severe_variance"], pvariance(counts))
        self.assertAlmostEqual(observed["selected_minus_uniform"], means[0]-fmean(means))
        self.assertAlmostEqual(observed["selected"]["net_gain"],
                               observed["base_mean"]-means[0]-.000025*3/16)
        self.assertLess(observed["randomization"]["paired_tail"]["q05"],
                        observed["randomization"]["paired_tail"]["q95"])
        self.assertEqual(observed, audit(b, p, pick(rosters[0]), y, groups))
        json.dumps(observed, allow_nan=False)

    def test_full_roster_tail_not_tail_of_individual_expectations(self):
        b, p = [.8]*4, [.805]*4
        r = audit(b, p, [.805, .8, .8, .8], [0]*4, [0]*4)
        self.assertAlmostEqual(r["uniform"]["severe"], 1)
        self.assertEqual(r["uniform"]["variance"], 0.)
        self.assertGreaterEqual(r["randomization"]["draws"], 1000)
        # Every draw includes one severe hit, though each person has 1/4 chance.
        self.assertAlmostEqual(r["randomization"]["paired_tail"]["mean"], .008025)
        self.assertAlmostEqual(r["randomization"]["tail"]["mean"], .805**2)
        self.assertAlmostEqual(r["uniform"]["mean"]-r["base_mean"], .008025/4)
        self.assertEqual(r["randomization"]["severe"]["sd"], 0.)

    def test_fractional_cut_and_no_available_seat(self):
        b = [.8]+[.1]*29
        p = [.805]+[.105]*29
        r = audit(b, p, p[:7]+b[7:], [0]*30, [0]*30)
        self.assertAlmostEqual(r["selected"]["paired_tail"], (.008025+.0005125)/1.5)
        self.assertEqual(r["selected"]["severe"], 1)
        r = audit(b, p, b, [0]*30, list(range(30)))
        self.assertEqual((r["quota"], r["fee_per_person"]), (0, 0.))
        self.assertEqual(r["randomization"]["paired_tail"]["mean"], 0.)
        self.assertEqual(r["uniform"]["variance"], 0.)

    def test_invalid_dose_budget_and_alignment(self):
        a, p = [.5]*8, [.505]*8
        s = [.505]+[.5]*3+[.505]+[.5]*3
        y, blocks = [0]*8, [0]*4+[1]*4
        variants = ((a, p, p[:2]+a[2:], y, blocks),  # total right, batches wrong
                    (a, a, s, y, blocks), (a, [.506]*8, s, y, blocks),
                    (a, p, [.495]+s[1:], y, blocks), (a, p, s, y[1:], blocks),
                    (a, p, s, y, [0.]*8), (a, p, s, y, [False]*8),
                    ([float("nan")]+a[1:], p, s, y, blocks), (a, p, s, [2]*8, blocks),
                    ([],)*5)
        for args in variants:
            with self.subTest(args=args), self.assertRaises(ValueError):
                audit(*args)
