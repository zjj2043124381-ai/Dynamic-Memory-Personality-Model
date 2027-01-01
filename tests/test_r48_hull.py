"""R48 same-topic lower bounds using anonymous synthetic daily packets."""
from collections import Counter
from itertools import product
from importlib.util import find_spec
import unittest

if find_spec("numpy") is None:
    raise unittest.SkipTest("R48 hull checks require NumPy")
if find_spec("psutil") is None:
    raise unittest.SkipTest("R48 hull checks require psutil")

import numpy as np

from dmpm.safe_strength import GATE, State, predict
from research.round48 import bounds, hull


def traces(history, fit):
    rows = {a: [] for a in hull.EXPERTS}
    for k in rows:
        predict(history, k, fit, trace=rows[k])
    return rows


class HullTests(unittest.TestCase):
    def test_exhaustive_binary_groups(self):
        for size in range(1, 5):
            for outcomes in product((0, 1), repeat=size):
                for lo, hi in ((0., 1.), (.25, .75), (.6, .6), (.875, 1.)):
                    tied, loose = hull.minima(size, sum(outcomes), lo, hi)
                    grid = [lo, hi]+[j/12 for j in range(13) if lo <= j/12 <= hi]
                    self.assertAlmostEqual(tied, min(sum((y-p)**2 for y in outcomes)
                                                    for p in grid))
                    self.assertAlmostEqual(loose, sum(min((y-p)**2 for p in grid)
                                                      for y in outcomes))
                    self.assertLessEqual(loose, tied+1e-14)

    def test_weight_by_items_then_days_and_relaxation(self):
        fit = [.5, .7]
        h = [[[], [[j, 0, 1] for j in range(4)]],
             [[[0, 1], [1, 0], [0, 0]], [[4, 1, 1]]],
             [[[0, 1]], []]]
        counts = Counter()
        tied, loose = hull.account(h, fit, traces(h, fit), counts)
        self.assertEqual(counts, dict(groups=3, targets=4, repeated_groups=1,
                                      mixed_groups=1, days=2))
        self.assertAlmostEqual(tied[-1], (.5/3+0.)/2)
        self.assertEqual(loose[-1], 0.)
        old = bounds.lower_bound(h, fit)
        for a, b in ((0, 0), (1, 3)):
            self.assertAlmostEqual(loose[a], old[b])
        for low, high in hull.EDGES:
            self.assertLessEqual(tied[high], tied[low]+1e-14)
        self.assertGreater(tied[1], loose[1])
        for j, a in ((0, "switch"), (1, "equal"), (2, "q"),
                     (3, "window"), (4, "adaptive")):
            self.assertLessEqual(tied[j], predict(h, a, fit)+1e-14)

    def test_distinct_additions_and_no_unearned_expert(self):
        state = State()
        state.update([[0, 0, 1], [1, 0, 1], [2, 0, 0]], [.5])
        edges = hull.intervals(state, 0, [.5], (.45, .1, .8, .3))
        self.assertEqual(edges[2], (.1, .5+.5/9))
        self.assertEqual(edges[3], (.45, .8))
        self.assertEqual(edges[4], (.3, .5+.5/9))
        self.assertEqual(edges[5], (.1, .8))
        self.assertEqual(edges[6], (.1, .8))

    def test_day_updates_do_not_leak_and_topics_do_not_merge(self):
        fit = [.35, .75]
        first = [[], [[0, 0, 1], [1, 1, 1], [2, 0, 0]]]
        target = [[0, 1], [1, 0]]
        h = [first, [target, []]]
        a = hull.account(h, fit, traces(h, fit), Counter())
        h[-1][1] = [[1, 1, 1]]*10
        b = hull.account(h, fit, traces(h, fit), Counter())
        self.assertEqual(a, b)
        self.assertEqual(a[0], a[1])
        self.assertEqual(a[0][-1], 0.)
        z = traces(h, fit)
        z["q"][0][1] = (.123,)
        h[1][0][1][0] = 0
        with self.assertRaises(ValueError):
            hull.account(h, fit, z, Counter())

    def test_account_tail_pairs_before_sorting(self):
        vals = np.array([.05, .9]+[.1]*19)
        tied = np.tile(vals, (len(hull.CLASSES), 1))
        scores = {a: np.array([.9, .05]+[.1]*19) for a in GATE}
        report = hull.summarize(tied, tied*.5, scores)
        self.assertAlmostEqual(report["locked"]["paired_cvar95_floor"]["q"], .85/1.05)
        self.assertEqual(report["locked"]["incompatible"], list(GATE))
        with self.assertRaises(ArithmeticError):
            hull.summarize(tied*.5, tied, scores)
        tied[1, 0] = .8
        with self.assertRaises(ArithmeticError):
            hull.summarize(tied, tied, scores)

    def test_invalid_group(self):
        for args in ((0, 0, 0., 1.), (2, 3, 0., 1.), (2, 1, 1., .1), (1, 1, 0., 1.2)):
            with self.assertRaises(ValueError):
                hull.minima(*args)


if __name__ == "__main__":
    unittest.main()
