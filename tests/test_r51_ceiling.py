"""R51 hindsight bounds checked by full enumeration on small rosters."""
from itertools import product
import json
from math import fsum
import unittest

from research.round51.ceiling import ceiling


class CeilingTests(unittest.TestCase):
    def test_every_sign_and_seat_combination(self):
        b = [.8, .4, .75, .1, .5, .9, .45, .6, .25]
        y = [0, 0, 0, 1, 1, 0, 0, 1, 1]
        p = [v+.005 if i % 2 == 0 else v-.005 for i, v in enumerate(b)]
        result = ceiling(b, p, y, [4]*len(b))
        self.assertEqual(result["quota"], 2)
        self.assertFalse(result["deployable"])
        for free, optional in product((False, True), repeat=2):
            values = []
            for signs in product((-1, 0, 1) if free else (0, 1), repeat=len(b)):
                k = sum(abs(s) for s in signs)
                if k > 2 or not optional and k < 2:
                    continue
                score = fsum((v+s*(u-v)-t)**2 for v, u, s, t in zip(b, p, signs, y))
                values.append((score, score+.000025*k))
            a = result[("free" if free else "fixed")+("_optional" if optional else "")]
            self.assertAlmostEqual(a["mean"], min(v[0] for v in values)/len(b))
            self.assertAlmostEqual(a["charged"], min(v[1] for v in values)/len(b))
        json.dumps(result, allow_nan=False)

    def test_no_borrowing_between_batches(self):
        b = [.8]*11
        r = ceiling(b, [.805]*11, [0]*4+[1]*7, [4]*4+[7]*4+[1]*3)
        # Only one favorable seat. The last three accounts supply no slot.
        self.assertEqual(r["fixed"]["actions"], 2)
        self.assertEqual(r["fixed_optional"]["actions"], 1)
        self.assertAlmostEqual(r["fixed"]["mean"]-r["base_mean"], (.008025-.001975)/11)
        self.assertAlmostEqual(r["fixed_optional"]["charged"]-r["base_mean"], -.00195/11)
        self.assertAlmostEqual(r["free"]["mean"]-r["base_mean"], (-.007975-.001975)/11)

    def test_charge_tie_and_zero_quota(self):
        r = ceiling([.005]*4, [0.]*4, [0]*4, [3]*4)
        self.assertEqual(r["fixed_optional"]["actions"], 1)
        self.assertEqual(r["fixed_optional"]["charged_actions"], 0)
        self.assertEqual(r["fixed_optional"]["charged"], r["base_mean"])
        r = ceiling([.7], [.705], [1], [3])
        self.assertEqual(r["quota"], 0)
        self.assertEqual(r["free"]["mean"], r["base_mean"])

    def test_reject_bad_dose_or_roster(self):
        for args in (([],)*4, ([.6], [.6], [1], [2]), ([.6], [.605], [2], [2]),
                     ([.6], [.605], [1], []), ([.6], [.605], [1], [False]),
                     ([.6], [float("nan")], [1], [2]), ([.002], [.007], [0], [2])):
            with self.assertRaises(ValueError):
                ceiling(*args)
