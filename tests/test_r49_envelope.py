"""Independent binary-label and convex bounds for R49, synthetic inputs only."""
from itertools import product
from math import inf, nan, nextafter, sqrt
from random import Random
from statistics import fmean
import unittest

from dmpm.dual_envelope import dual, excess, minimax, project


def _loss(p, b, y):
    return (p-y)**2-(b-y)**2


def _worst(p, b):
    return max(_loss(p, b, y) for y in (0, 1))


class EnvelopeTests(unittest.TestCase):
    def test_excess_label_enumeration_and_complement(self):
        grid = [i/20 for i in range(21)]
        for p, b in product(grid, repeat=2):
            self.assertAlmostEqual(excess(p, b), _worst(p, b), delta=5e-16)
            self.assertAlmostEqual(excess(p, b), excess(1-p, 1-b), delta=5e-16)
            self.assertEqual(excess(p, p), 0.)

    def test_project_exact_interval_and_inactive_proposals(self):
        for u, b, tau in product((0., .01, .25, .5, .75, .99, 1.), repeat=3):
            p = project(u, b, tau)
            lo, hi = 1-sqrt((1-b)**2+tau), sqrt(b*b+tau)
            self.assertAlmostEqual(p, min(hi, max(lo, u)), delta=1e-15)
            self.assertLessEqual(_worst(p, b), tau+1e-15)
            self.assertTrue(min(u, b) <= p <= max(u, b))
            self.assertAlmostEqual(1-p, project(1-u, 1-b, tau), delta=1e-15)
            if abs(u-p) > 1e-8:
                self.assertGreater(_worst((u+p)/2, b), tau)
        self.assertEqual(project(.3, .5, 0), .5)
        self.assertEqual(project(.9, .4, 2), .9)
        self.assertEqual(project(.41, .4), .41)
        self.assertAlmostEqual(project(1, .5), sqrt(.26))

    def test_projection_near_zero_and_machine_boundaries(self):
        # A single inward rounding step can leave a one-ulp overrun.
        b, tau = .9279230794125497, .9944478336243383
        p = project(0., b, tau)
        self.assertLessEqual(excess(p, b), tau)
        self.assertEqual(project(p, b, tau), p)
        for b in (0., nextafter(0., 1.), 1e-12, .5, nextafter(1., 0.), 1.):
            for u in (0., 1.):
                for tau in (0., 1e-24, 1e-16, .01):
                    p = project(u, b, tau)
                    self.assertTrue(min(u, b) <= p <= max(u, b))
                    self.assertLessEqual(excess(p, b), tau)

    def test_reversal_and_shared_budget_counterexample(self):
        p, floor = minimax(.1, .4)
        self.assertAlmostEqual(p, .325)
        self.assertAlmostEqual(floor, .095625)
        self.assertAlmostEqual(dual(.1, .4, .675), floor)
        self.assertGreater(project(0., .4), project(1., .1))
        self.assertEqual(minimax(0, 1), (.5, .25))
        self.assertEqual(minimax(.41, .41), (.41, 0.))

    def test_grid_symmetry_and_duality(self):
        grid = [k/8 for k in range(9)]
        probes = [k/100 for k in range(101)]
        for a, b in product(grid, repeat=2):
            p, value = minimax(a, b)
            self.assertEqual((p, value), minimax(b, a))
            mirror, cost = minimax(1-a, 1-b)
            self.assertAlmostEqual(p, 1-mirror)
            self.assertAlmostEqual(value, cost)
            self.assertAlmostEqual(value, max(_worst(p, a), _worst(p, b)))
            self.assertAlmostEqual(value, dual(a, b, 1-p if a <= b else p))
            pairs = [(_worst(q, a), _worst(q, b)) for q in probes]
            self.assertLessEqual(value, min(max(x, y) for x, y in pairs)+1e-14)
            for t in grid:
                bound = dual(a, b, t)
                self.assertAlmostEqual(bound, dual(b, a, 1-t))
                self.assertLessEqual(bound, value+1e-14)
                self.assertGreaterEqual(bound, 0.)
                self.assertLessEqual(bound, min(t*x+(1-t)*y for x, y in pairs)+1e-14)
                if t in (0., 1.):
                    self.assertEqual(bound, 0.)

    def test_fixed_panel_tail_bound_for_all_binary_labels(self):
        # Each account has a one-item and a two-item day. Use the same alpha
        # for every comparison. CVaR95 has mass 2.15 accounts here.
        def tail(v):
            return min(z+20*fmean(max(x-z, 0.) for x in v) for z in v)

        def score(v):
            return (v[0]+(v[1]+v[2])/2)/2

        rng = Random(4901)
        panel = [[(rng.random(), rng.random(), rng.random()) for _ in range(3)]
                 for _ in range(43)]
        worst = []
        for j in (1, 2):
            harms = []
            for rows in panel:
                actual = max(score([_loss(r[0], r[j], y) for r, y in zip(rows, ys)])
                             for ys in product((0, 1), repeat=3))
                self.assertAlmostEqual(actual, score([excess(r[0], r[j]) for r in rows]))
                harms.append(actual)
            worst.append(tail(harms))
        for t in (0., .2, .5, .73, 1.):
            lower = [score([dual(a, b, t) for _, a, b in rows]) for rows in panel]
            self.assertLessEqual(tail(lower), max(worst)+1e-14)

    def test_invalid_values(self):
        for bad in (True, None, "0.2", nan, inf, -inf, -.01, 1.01):
            for fn in (excess, project, minimax, dual):
                with self.assertRaises(ValueError):
                    fn(bad, .5)
                with self.assertRaises(ValueError):
                    fn(.5, bad)
            with self.assertRaises(ValueError):
                dual(.5, .7, bad)
            if bad != 1.01:
                with self.assertRaises(ValueError):
                    project(.5, .7, bad)


if __name__ == "__main__":
    unittest.main()
