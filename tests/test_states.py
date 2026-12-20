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


def _week_fixture():
    return [[(j//2+1, 42000*j, float((j+2*i)%11*8)) for j in range(12)]
            for i in range(5)]


class WeekTests(unittest.TestCase):
    def test_reader_ignores_features_and_future_centering(self):
        data = (b"id,datestamp,day,raw_value,ipsatized_value,sensor\n"
                b"z,2020-01-04T18:26:04Z,4,21,82,z\n"
                b"z,2020-01-03T18:26:04Z,3,45,-40,xx\n")
        expected = [[(3, 0., 45.), (4, 86400., 21.)]]
        self.assertEqual(list(states._week_rows(data)), expected)
        with self.assertRaises(ValueError):
            states._week_file(data)

    def test_day_assignment_and_no_future_tuning(self):
        one = _week_fixture()[1]
        two = [*one[:8], (6, 780000, 91.)]
        self.assertEqual(states._week_select(one), states._week_select(two))
        self.assertEqual(len(list(states._week_predictions(one))), 6)
        past = list(states._week_predictions(one, frozen=True))
        self.assertEqual(past[2][2], past[-1][2])
        self.assertNotEqual(past[-1][2], list(states._week_predictions(one))[-1][2])
        self.assertEqual(states._week_select(one[:6]), None)
        self.assertEqual(states._week_select(one[4:]), None)

    def test_early_eligibility_without_final_length_screen(self):
        groups = _week_fixture()
        first = states.week_study(groups)
        groups[0] = groups[0][:9]
        changed = states.week_study(groups)
        self.assertEqual(first["early_rule"]["calendar_counts"], changed["early_rule"]["calendar_counts"])
        self.assertEqual(changed["early_rule"]["people"], 5)
        self.assertEqual(changed["ten_or_more"]["people"], 4)
        self.assertEqual(changed["early_rule"]["rolling"]["records"], 17)
        self.assertIsNone(states.week_study([p[:9] for p in groups])["ten_or_more"])
        for mode in ("rolling", "frozen"):
            result = changed["early_rule"][mode]
            self.assertAlmostEqual(result["gain"]["personal"]["mean"],
                                   2*result["alignment"]-result["movement"])

    def test_no_ambiguous_times_or_scores(self):
        good = _week_fixture()
        for bad in ([], [(0, 10, 30)], [(1, 1, 120)], [(2, 6, 20), (1, 7, 70)],
                    [(1, 1, 50), (1, 1, 20)]):
            with self.assertRaises(ValueError):
                states.week_study([*good, bad])

    def test_excluding_latest_from_older_signals(self):
        high = [(0., 0.), (.2, .3), (.6, .8), (1., .9)]
        low = [*high[:-1], (1., -.2)]
        level, a = states._features(high, 1.25)
        _, b = states._features(low, 1.25)
        self.assertEqual(a[2:], b[2:])
        self.assertAlmostEqual(.5*a[0], a[1])
        self.assertNotEqual(a[0], b[0])
        self.assertAlmostEqual(level, .5)
        with self.assertRaises(ValueError):
            states._features(high, 1.0)
        self.assertAlmostEqual(states._features(high, 2.25)[1][3], a[3])
        self.assertNotAlmostEqual(states._features(high, 2.25)[1][2], a[2])


try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "optional NumPy dependency")
class StateTransferTests(unittest.TestCase):
    def test_later_target_scores_cannot_change_any_coefficient(self):
        a, b = _groups(_sample()), _week_fixture()
        v = states.transfer(a, b, 8)
        self.assertEqual(v, states.transfer(a, b, 8))
        b[0] = [(day, t, y if day <= 4 else 99.) for day, t, y in b[0]]
        alt = states.transfer(a, b, 0)
        for name in v:
            self.assertEqual(v[name]["parameters"], alt[name]["parameters"])
        self.assertNotEqual(v["long_to_week"]["mse"], alt["long_to_week"]["mse"])
        self.assertEqual(v["week_to_long"]["mse"], alt["week_to_long"]["mse"])
        for bad in (-1, 1, True, 1.5):
            with self.assertRaises(ValueError):
                states.transfer(a, b, bad)

    def test_training_summary_gives_equal_weight_to_people(self):
        a = [(i/8, float(i*i), i >= 5) for i in range(8)]
        b = [(i/8, float(i%5), i >= 9) for i in range(11)]
        per_person, target = states._design([a, b])
        for i, rows in enumerate((a, b)):
            check = []
            for j, (t, y, held) in enumerate(rows):
                if j >= 3 and not held:
                    mean, x = states._features([(s, r) for s, r, _ in rows[:j]], t)
                    check.append([*x, y-mean])
            expected = np.mean([np.outer(r[:-1], r) for r in check], axis=0)
            np.testing.assert_allclose(expected, per_person[i], atol=1e-11)
        self.assertEqual([len(v) for v in target], [3, 2])

    def test_affine_scale_and_zero_variance(self):
        a, b = _groups(_sample()), _week_fixture()
        shifted = [[(d, t, y*.5+5) for d, t, y in seq] for seq in b]
        actual = states.transfer(a, b, 0)
        alt = states.transfer(a, shifted, 0)
        for name in states._ARMS:
            np.testing.assert_allclose(actual["week_to_long"]["parameters"][name],
                                       alt["week_to_long"]["parameters"][name], atol=1e-10)
        constant = [[(d, t, 10.) for d, t, _ in seq] for seq in b]
        result = states.transfer(a, constant, 0)
        self.assertEqual(result["long_to_week"]["mse"]["both"], 0)
        self.assertEqual(result["week_to_long"]["parameters"]["both"], [0.]*4)
        json.dumps(result, allow_nan=False)



if __name__ == "__main__":
    unittest.main()
