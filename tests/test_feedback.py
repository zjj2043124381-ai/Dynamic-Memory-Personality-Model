"""Independent checks on the fixed observation/intervention counterexample."""

import json
import unittest
from fractions import Fraction as F
from itertools import product
from math import comb

from dmpm import feedback as fb


class FeedbackTests(unittest.TestCase):
    def test_likelihood_and_independent_state_paths(self):
        e, r = fb.E, fb.SLOW
        for bits in product("01", repeat=4):
            word = "".join(bits)
            mass = F(1)
            for t, b in enumerate(word):
                p = fb.forecast(word[:t], e, r)
                mass *= p if b == "1" else 1-p
            direct = F(0)
            for path in product((-1, 1), repeat=4):
                prob = F(1, 2)
                for i, sign in enumerate(path):
                    prob *= (1+sign*e*(2*int(bits[i])-1))/2
                    if i:
                        prob *= (1+path[i-1]*sign*r)/2
                direct += prob
            self.assertEqual(mass, direct)
        result = fb._natural(6, e, r)
        self.assertEqual((result["prefixes"], result["mass"], result["max_gap"]), (126, 1., 0.))

    def test_intervening_changes_the_write_rule(self):
        self.assertEqual(fb.forecast(""), F(1, 2))
        self.assertEqual(fb.forecast("1")-fb.forecast("0"), fb.R*fb.E**2)
        for word in (fb.A, fb.B, fb.C, fb.D):
            self.assertEqual(fb.forecast(word, write=0), F(1, 2))
            self.assertEqual(fb.forecast(word, r=0), F(1, 2))
            self.assertEqual(fb.forecast(word, e=0), F(1, 2))
        self.assertEqual(fb.forecast(fb.A, r=1), fb.forecast(fb.C, r=1))
        self.assertLess(fb._gaps(write=F(1, 2))[0], 0)
        for word in ("+-", 11, None):
            with self.assertRaises(ValueError):
                fb.forecast(word)
        for args in (dict(e=1), dict(e=-1), dict(r=-1), dict(r=1.1), dict(write=float("nan"))):
            with self.assertRaises(ValueError):
                fb.forecast("10", **args)

    def test_first_unrestricted_reversal(self):
        res = [fb._search(n, fb.E, fb.R, matched=False) for n in range(1, 6)]
        self.assertEqual([x["reversals"] for x in res], [0, 0, 0, 0, 1])
        five = res[-1]
        self.assertEqual((five["pairs"], five["groups"]), (496, 121))
        a, b, c, d = five["example"]
        self.assertGreater(fb.forecast(a), fb.forecast(b))
        self.assertLess(fb.forecast(c), fb.forecast(d))
        self.assertEqual([int(i)-int(j) for i, j in zip(a, b)],
                         [int(i)-int(j) for i, j in zip(c, d)])

    def test_matched_and_mixed_counterexample(self):
        words = (fb.A, fb.B, fb.C, fb.D, fb.EXTRA)
        self.assertEqual({fb._summary(w) for w in words}, {("0", "1", 5, 5)})
        self.assertTrue(all(int(a)-int(b) == int(c)-int(d)
                            for a, b, c, d in zip(*words[:4])))
        self.assertEqual(fb.D[-4:], fb.EXTRA[-4:])
        decision = fb._additional()
        self.assertEqual((decision["original"], decision["extra"]), (fb.D, fb.EXTRA))
        mixture = fb._mixture()
        self.assertEqual(mixture["extra_gap"], 0.)
        self.assertAlmostEqual(sum(mixture["weights"]), 1.)
        self.assertAlmostEqual(decision["margin"], float(fb._gaps()[-1]))

    def test_exact_rectangle_bounds(self):
        for a, b in [(fb.A, fb.B), (fb.D, fb.C), (fb.D, fb.EXTRA)]:
            lo, hi = fb._bounds(a, b)
            self.assertGreater(lo, F(1, 100))
            for e, r in product((F(1, 2), fb.E, F(7, 10)), (F(9, 10), fb.SLOW, F(39, 40))):
                diff = fb.forecast(a, e, r)-fb.forecast(b, e, r)
                self.assertTrue(lo <= diff <= hi)
            self.assertEqual(fb._bounds(b, a), (-hi, -lo))

    def test_binomial_cutoffs_and_power(self):
        for n in range(1, 31):
            k, size = fb._critical(n)
            self.assertLessEqual(size, .025)
            self.assertGreater(size+comb(n, k-1)/2**n, .025)
            for p in (.28, .50, .53, .95):
                direct = sum(comb(n, x)*p**x*(1-p)**(n-x) for x in range(k, n+1))
                self.assertAlmostEqual(fb._tail(n, k, p), direct)
        with self.assertRaises(ValueError):
            fb._allocation((64,), (0., 0.))

    def test_fixed_budget(self):
        power = fb.allocation_grid()
        self.assertEqual(power["candidates"], comb(47, 2))
        self.assertEqual(power["selected"]["total"], power["equal"]["total"])
        self.assertEqual([t["n"] for t in power["selected"]["tests"]], [3200, 2048, 896])
        self.assertAlmostEqual(power["selected"]["all_pass"], .8612541493952933, places=12)
        json.dumps(power, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
