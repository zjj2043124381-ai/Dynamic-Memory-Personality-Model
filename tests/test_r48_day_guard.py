"""Exact equivalence to the exploratory cell 10 on synthetic histories."""
from copy import deepcopy
from random import Random
import unittest

from dmpm.day_guard import predict
from research.round48.cache import _reuse
from research.round48.factorial import cross


class DayGuardTests(unittest.TestCase):
    def _compare(self, h, fit):
        old = deepcopy(h)
        ref, got = [], []
        expected = cross(h, fit, trace=ref)["10"]
        actual = predict((day for day in h), "guard10", fit, trace=got)
        self.assertEqual(actual, expected)
        self.assertEqual(got, [day["10"] for day in ref])
        self.assertEqual(actual, predict(h, "guard10", fit))
        expanded = []
        self.assertEqual(actual, _reuse(iter(h), "guard10", fit, predict, True, expanded))
        self.assertEqual(expanded, got)
        self.assertEqual(h, old)
        return got

    def test_full_day_order_invariance_and_day_boundary(self):
        c = [[1, 0, 1], [2, 0, 1], [3, 0, 1], [4, 0, 0]]
        t = [[0, 1], [0, 0], [0, 0]]
        p = self._compare([[[], c], [t, []]], [.5])
        self.assertEqual(p[0], [p[0][0]]*3)
        self.assertEqual(p, self._compare([[[], c[::-1]], [t, []]], [.5]))
        q = self._compare([[[], c[:3]], [[], c[3:]], [t, []]], [.5])
        self.assertNotEqual(p, q)

    def test_target_blindness_and_same_day_lag(self):
        h = [[[], [[1, 0, 0], [1, 0, 1], [2, 0, 1]]],
             [[], [[3, 0, 1], [4, 0, 1]]],
             [[[0, 0]], [[5, 0, 0]]], [[[0, 1]], []]]
        first = self._compare(h, [.5])
        h[2][0][0][1] = 1
        self.assertEqual(first, self._compare(h, [.5]))
        h[2][1][0][2] = 1
        other = self._compare(h, [.5])
        self.assertEqual(first[0], other[0])
        self.assertNotEqual(first[1], other[1])

    def test_signal_floor_and_gate_boundaries(self):
        c = [[j, 0, int(j < 25)] for j in range(49)]
        h = [[[], c], [[[0, 0]], [[50, 0, 1]]], [[[0, 0]], []]]
        x, y = self._compare(h, [.5])
        self.assertEqual(x, [.5])
        self.assertGreater(y[0], .5)
        for base in (.599999, .6, .999, .001, .18333333333330332):
            self._compare([[[], [[j, 0, int(j == 0)] for j in range(3)]],
                           [[[0, 1]], []]], [base])

    def test_random_unequal_days_and_multiple_topics(self):
        rng = Random(4810)
        fit = [.009, .2, .6, .99]
        for _ in range(24):
            h = [[[], [[j, j%3, rng.randrange(2)] for j in range(5)]]]
            for d in range(15):
                ts = [[rng.randrange(4), rng.randrange(2)] for _ in range(d%5)]
                cs = [[rng.randrange(15), rng.randrange(4), rng.randrange(2)]
                      for _ in range(rng.randrange(16))]
                h.append([ts, cs])
            original = self._compare(h, fit)
            self.assertEqual(original, self._compare([[ts, cs[::-1]] for ts, cs in h], fit))

    def test_missing_support_targets_and_unknown_arm(self):
        early = [[[], [[1, 0, 0], [1, 0, 1], [2, 0, 1]]], [[[0, 0]], [[3, 0, 1]]]]
        with self.assertRaises(ValueError):
            predict(iter(early), "guard10", [.5])
        with self.assertRaises(ValueError):
            predict([[[], [[j, 0, 1] for j in range(3)]]], "guard10", [.5])
        with self.assertRaises(ValueError):
            predict(early, "unordered", [.5])


if __name__ == "__main__":
    unittest.main()
