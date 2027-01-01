"""R48 label-free reserve. Independent, synthetic checks only."""
from itertools import product
from math import inf, nan, sqrt
from statistics import fmean
import unittest

from dmpm.loss_reserve import day, margin, project


def surplus(i, a, w, p, y):
    return (1-w)*(i-y)**2 + w*(a-y)**2 - (p-y)**2


class ReserveTests(unittest.TestCase):
    def test_enumerate_independent_bounds(self):
        for i, a, w, q, c in product((0., .1, .7, 1.), (0., .4, .9, 1.),
                                     (0., .1, .5, .9, 1.), (0., .3, .96, 1.),
                                     (0., .005, 1., 5.)):
            p = project(i, a, w, q, c)
            lo = max(min(i, a), 1-sqrt((1-w)*(1-i)**2+w*(1-a)**2+c))
            hi = min(max(i, a), sqrt((1-w)*i*i+w*a*a+c))
            self.assertAlmostEqual(p, min(hi, max(lo, q)), places=14)
            self.assertTrue(min(i, a) <= p <= max(i, a))
            actual = min(surplus(i, a, w, p, y) for y in (0, 1))
            self.assertAlmostEqual(actual, margin(i, a, w, p), places=14)
            self.assertGreaterEqual(actual+c, -1e-14)

    def test_moving_weight_can_harm(self):
        # Each interpolant satisfies its own two-label bound.
        cases = ((.5, .6, .9, 0), (.5, .65, .5, 1))
        p = [(1-w)*i+w*a for i, a, w, _ in cases]
        for x, (i, a, w, _) in zip(p, cases):
            self.assertGreaterEqual(margin(i, a, w, x), 0)
        anchor = fmean((a-y)**2 for _, a, _, y in cases)
        changed = fmean((x-r[3])**2 for x, r in zip(p, cases))
        self.assertAlmostEqual(anchor, .24125)
        self.assertAlmostEqual(changed, .2643625)
        self.assertLess(anchor, .25)
        self.assertGreater(changed, .25)

    def test_a_subset_must_not_inherit_the_full_panel_guarantee(self):
        # The first day earns enough credit to subsidize a later decision.
        c, loss, anchor = 0., [], []
        for a, q, y in ((.9, .7, 1), (.6, .58, 0), (.65, .575, 1)):
            p, c = day([.5], [a], .5, [q], c)
            loss.append((p[0]-y)**2)
            anchor.append((a-y)**2)
        self.assertLess(fmean(loss), .25)
        self.assertLess(fmean(anchor[1:]), .25)
        self.assertGreater(fmean(loss[1:]), .25)

    def test_no_intra_day_borrowing(self):
        block, c = day([.5, .5], [.9, .6], .5, [.7, .6], 0.)
        self.assertAlmostEqual(block[1], sqrt(.305))
        self.assertAlmostEqual(c, .02)
        self.assertEqual(day([.5, .5], [.6, .9], .5, [.6, .7], 0.), (block[::-1], c))
        _, saved = day([.5], [.9], .5, [.7], 0.)
        self.assertAlmostEqual(saved, .04)
        later, remaining = day([.5], [.6], .5, [.6], saved)
        self.assertAlmostEqual(later[0], sqrt(.345))
        self.assertGreater(later[0], block[1])
        self.assertAlmostEqual(remaining, 0.)

    def test_unequal_days_every_prefix_and_label_vector(self):
        batches = [([.5], [.9], [.7]),
                   ([.5, .7, .25], [.6, .2, .25], [1., 0., 1.]),
                   ([.4, .6], [.8, .2], [1., 0.])]
        for bits in product((0, 1), repeat=6):
            balance = cumulative = 0.
            labels = iter(bits)
            for i, a, q in batches:
                p, balance = day(i, a, .5, q, balance)
                cumulative += fmean(surplus(x, z, .5, r, next(labels))
                                    for x, z, r in zip(i, a, p, strict=True))
                self.assertGreaterEqual(cumulative+1e-14, balance)
                self.assertGreaterEqual(balance, 0.)

    def test_boundaries_and_unused_allowance(self):
        self.assertEqual(project(.2, .8, 0., .7), .2)
        self.assertEqual(project(.8, .2, 1., .7), .2)
        self.assertEqual(project(.3, .3, .9, 1., 100.), .3)
        self.assertGreater(project(0., 1e-180, .5, 1.), 0.)
        for w in (0., .1, .5, .9, 1.):
            i, a = .81, .07
            p, c = day([i], [a], w, [(1-w)*i+w*a], 0.)
            self.assertAlmostEqual(p[0], (1-w)*i+w*a)
            self.assertAlmostEqual(c, w*(1-w)*(i-a)**2)

    def test_bad_inputs(self):
        for bad in (-.01, 1.01, nan, inf, -inf, True, "0.5", None):
            for pos in range(4):
                args = [.4, .6, .5, .5]
                args[pos] = bad
                with self.assertRaises(ValueError):
                    project(*args)
                with self.assertRaises(ValueError):
                    margin(*args)
                with self.assertRaises(ValueError):
                    day([args[0]], [args[1]], args[2], [args[3]], 0.)
        for c in (-.01, inf, nan, False):
            with self.assertRaises(ValueError):
                project(.2, .6, .5, .4, c)
            with self.assertRaises(ValueError):
                day([.2], [.6], .5, [.4], c)
        for args in (([], [], []), ([.4], [], [.6]), ([.4], [.7], [.6, .8])):
            with self.assertRaises(ValueError):
                day(args[0], args[1], .5, args[2], 0.)


if __name__ == "__main__":
    unittest.main()
