"""Synthetic invariants for the independent repeated-measures check."""

import io
import json
import unittest

from dmpm import states


def _sample():
    return [[(t, 1. + ((i+1)*t + i*i) % 7)
             for t in (0, 1, 3, 7, 12, 14, 15, 17, 18, 21, 23, 24, 27, 28, 31, 35)]
            for i in range(6)]


def _groups(series):
    return [[(t*86400, (x,)*5) for t, x in seq] for seq in series]


class StateTests(unittest.TestCase):
    def test_release_guard(self):
        for data in (b"", b"not a table", b"x"*182871):
            with self.assertRaises(ValueError):
                states.load_public(io.BytesIO(data))

    def test_calendar_average_and_common_gap(self):
        past = [(0., 7.), (7., 1.)]
        self.assertAlmostEqual(states._average(past, 8, 7), 3.)
        self.assertAlmostEqual(states._average(past, 9e6, 7), 3.)
        self.assertEqual(states._average(past, 10, None), 4.)
        self.assertAlmostEqual(states._average(past, 8, 1, visits=True), 3.)
        self.assertLess(states._average(past, 8, 1), 1.1)
        with self.assertRaises(ValueError):
            states._average(past, 7, 1)

    def test_boundaries_and_no_peek(self):
        seq = [(0, 1), (21, 3), (27, 5), (28, 7), (29, 6)]
        rows = list(states._window(seq, 21, 28))
        self.assertEqual([r[0] for r in rows], [21, 27])
        self.assertEqual([r[2][0] for r in rows], [1, 2])
        rolling = list(states._window(seq, 28, 31))
        fixed = list(states._window(seq, 28, 31, freeze=True))
        self.assertEqual(rolling[0], fixed[0])
        self.assertEqual(rolling[1][2][0], 4)
        self.assertEqual(fixed[1][2][0], 3)
        self.assertEqual(fixed[1][4], 5)
        # Replacement cannot affect its own or an earlier forecast.
        modified = list(states._window(seq[:-2] + [(28, 1), (29, 2)], 28, 31))
        self.assertEqual(rolling[0][2:], modified[0][2:])
        self.assertNotEqual(rolling[1][2], modified[1][2])

    def test_shared_calendar_and_absent_future(self):
        series = _sample()
        series[0] = [(t, x) for t, x in series[0] if t < 28]
        series[1] = [(t, x) for t, x in series[1] if t >= 21]
        series[2] = [(t, x) for t, x in series[2] if t < 21 or t >= 28]
        report = states.study(_groups(series))
        q = report["traits"]["extraversion"]
        self.assertEqual((q["calibrated"], q["people"]), (4, 3))
        self.assertEqual(q["rolling"]["records"], 9)
        self.assertEqual(report["window_counts"], [45, 20, 15])
        self.assertEqual(sum(q["calendar_counts"]), 3)
        json.dumps(report, allow_nan=False)

    def test_locks_ignore_test_rows_including_their_number(self):
        series = _sample()
        old = states._locks(series)
        edited = [[(t, x) for t, x in p if t < 28] + [(28, 7.)] for p in series]
        self.assertEqual(states._locks(edited), old)
        edited[0] = [(t, 1.) for t, _ in series[0]]
        new = states._locks(edited)
        self.assertEqual(new[0][2:], old[0][2:])
        self.assertEqual(new[0][:2], (0, 0))

    def test_same_time_slot_is_historical(self):
        seq = [(0., 2.), (.25, 5.), (28., 1.), (28.75, 6.)]
        a, b = states._window(seq, 28, 29)
        self.assertEqual(a[-1], 2.)
        self.assertAlmostEqual(b[-1], 8/3)

    def test_mixture_and_loss_decomposition(self):
        self.assertEqual(states._weight([None, (0, 0)]), 0)
        self.assertEqual(states._weight([(2, 1), (0, 3)]), .5)
        self.assertEqual(states._weight([(-2, 1)]), 0)
        self.assertEqual(states._weight([(5, 1)]), 1)
        series = _sample()
        # An uneven number of test rows must still give each person equal weight.
        series[0] = series[0][:-2]
        q = states._evaluate(series)
        for k in ("rolling", "frozen"):
            report = q[k]
            a = report["diagnostic"]["alignment"]
            b = report["diagnostic"]["movement"]
            for p, weight in (("personal", 1.), ("quarter", .25)):
                self.assertAlmostEqual(report["mse"]["mean"] - report["mse"][p],
                                       2*weight*a - weight**2*b, places=13)

    def test_permutation_invariance_and_constant_ratings(self):
        g = _groups([[(t, 5.) for t, _ in row] for row in _sample()])
        result = states.study(g)
        self.assertEqual(result, states.study(g[::-1]))
        for row in result["traits"].values():
            self.assertEqual(row["calendar_counts"][0], 6)
            self.assertEqual(row["rolling"]["mse"]["mean"], 0.)
            self.assertEqual(row["frozen"]["minus_personal"]["mean"]["same"], 6)

    def test_invalid_inputs(self):
        g = _groups(_sample())
        for bad in ([], [g[0]], [[], g[1]], [g[0]*2, g[1]],
                    [[(0, (1., 2.))], g[1]], [[(0, (float("nan"),)*5)], g[1]]):
            with self.assertRaises(ValueError):
                states.study(bad)


if __name__ == "__main__":
    unittest.main()
