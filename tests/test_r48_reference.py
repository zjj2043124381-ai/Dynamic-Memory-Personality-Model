"""Independent R48 batch reference, compared only on synthetic histories."""
from copy import deepcopy
from math import sqrt
from random import Random
import unittest

from research.round48.reference import reference


def _edge(i, a, w, high):
    if high:
        return sqrt((1-w)*i*i + w*a*a)
    return 1-sqrt((1-w)*(1-i)**2 + w*(1-a)**2)


class ReferenceTests(unittest.TestCase):
    def test_distinct_first_outcomes_and_step_weights(self):
        fit = [.25, .5]
        h = [[[], [[1, 0, 1], [1, 0, 0], [2, 0, 1], [3, 1, 1], [4, 0, 0]]],
             [[[0, 0], [1, 1], [0, 1]], []]]
        p, = reference(h, fit)
        # Global sum 1.5 over 5 steps, including both events from source 1.
        a = .25+.75*(1.5/11)+.25*(1/10)
        self.assertAlmostEqual(p[0], _edge(.25, a, .72, True))
        self.assertEqual(p[0], p[2])
        swapped = deepcopy(h)
        swapped[0][1][:2] = swapped[0][1][1::-1]
        self.assertAlmostEqual(reference(swapped, fit)[0][0], _edge(.25, a, .85, True))

    def test_prior_boundary_and_clipping(self):
        for i in (.599, .6, .998, .002):
            for y in (0, 1):
                h = [[[], [[j, 0, y] for j in range(3)]], [[[0, 1]], []]]
                p = reference(h, [i])[0][0]
                prior = min(.99, max(.01, i))
                anchor = min(.99, max(.01, i+(y-i)/3))
                if abs((y-i)/3) <= .05:
                    anchor = prior
                w = .72 if y else .85
                high = (anchor > prior) == (prior < .6)
                self.assertAlmostEqual(p, _edge(prior, anchor, w, high))

    def test_dead_zone_inclusive_and_fifty_steps(self):
        for i, labels in ((.375, [1, 1, 0, 0]), (.625, [0, 0, 1, 1])):
            h = [[[], [[j, 0, y] for j, y in enumerate(labels)]], [[[0, 1]], []]]
            self.assertEqual(reference(h, [i]), [[i]])
        c = [[j, 0, int(j < 25)] for j in range(49)]
        h = [[[], c], [[[0, 0]], [[49, 0, 1]]], [[[0, 1]], []]]
        a, b = reference(h, [.5])
        self.assertEqual(a, [.5])
        self.assertAlmostEqual(b[0], _edge(.5, .5+1/56, .72, True))

    def test_dead_zone_float_and_true_signal(self):
        from dmpm.safe_strength import State

        context = [[j, 0, y] for j, y in enumerate([1, 0, 0, 0, 0])]
        h = [[[], context], [[[0, 1]], []]]
        # M=(1-5*.09)/11=.05 exactly in decimal. Sequential addition can
        # round above .05. The guard is narrow and does not mask real shifts.
        for i in (.09, .09-1e-14, .09-1e-12):
            s = State()
            s.update(context, [i])
            p = reference(h, [i])[0][0]
            if i >= .09-1e-14:
                self.assertEqual(p, i)
            else:
                self.assertGreater(p, i+.04)
            self.assertAlmostEqual(s.forecast(0, [i]), p, places=12)

    def test_tied_first_sources_can_flip_account_harm(self):
        from dmpm.safe_strength import State

        # Two possible orders of one unresolved time slot. The residual
        # and next-day targets are identical. Only first-three membership moves.
        targets = [[0, int(j < 7)] for j in range(13)]
        for order, w, sign in (([1, 1, 1, 0], .72, -1), ([0, 1, 1, 1], .85, 1)):
            context = [[j, 0, y] for j, y in enumerate(order)]
            h = [[[], context], [targets, []]]
            p = reference(h, [.5])[0][0]
            self.assertAlmostEqual(p, _edge(.5, .6, w, True))
            s = State()
            s.update(context, [.5])
            self.assertAlmostEqual(s.forecast(0, [.5]), p, places=12)
            excess = sum((p-y)**2-.25 for _, y in targets)/len(targets)
            self.assertGreater(sign*excess, 0.)

    def test_targets_and_unreleased_context_cannot_leak(self):
        h = [[[], [[1, 0, 1], [2, 0, 1], [3, 0, 1]]],
             [[[0, 0], [1, 1]], [[4, 1, 0]]],
             [[], [[5, 1, 0]]], [[[0, 0]], []]]
        fit = [.5, .6]
        expected = reference(h, fit)
        self.assertEqual(list(map(len, expected)), [2, 1])
        self.assertAlmostEqual(expected[0][1], _edge(.6, .6+.75*1.5/9, .72, False))
        changed = deepcopy(h)
        for t, _ in changed:
            for row in t:
                row[1] = 1-row[1]
        self.assertEqual(reference(changed, fit), expected)
        changed[1][1][0][2] = 1
        self.assertEqual(reference(changed[:2], fit), expected[:1])
        self.assertNotEqual(reference(changed, fit)[1], expected[1])

    def test_no_eligible_prefix(self):
        self.assertEqual(reference([[[], []]], [.5]), [])
        with self.assertRaises(ValueError):
            reference([[[], [[1, 0, 1]]*3], [[[0, 0]], [[2, 0, 1], [3, 0, 1]]]], [.5])

    def test_compact_parity(self):
        from dmpm.safe_strength import State
        rng = Random(48071)
        fit = [.002, .25, .5, .599, .6, .8, .998]
        for run in range(32):
            h = [[[], [[j, j, int(j > 0 or run % 2)] for j in range(3)]]]
            for _ in range(24):
                t = [[rng.randrange(7), rng.randrange(2)] for _ in range(rng.randrange(6))]
                c = [[rng.randrange(9), rng.randrange(7), rng.randrange(2)]
                     for _ in range(rng.randrange(8))]
                h.append([t, c])
            state, actual = State(), []
            for t, c in h:
                if t:
                    actual.append([state.forecast(k, fit) for k, _ in t])
                state.update(c, fit)
            for a, b in zip(reference(h, fit), actual, strict=True):
                for x, y in zip(a, b, strict=True):
                    self.assertLessEqual(abs(x-y), 1e-12)


if __name__ == "__main__":
    unittest.main()
