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

    def test_online_adjustment_matches_independent_least_squares(self):
        rng = np.random.default_rng(734)
        sample = [[(i/5, float(rng.uniform(.05, .95)), i//4, i >= 13)
                   for i in range(19+j)] for j in range(5)]
        data = states._slot_design(sample, 4, "recorded", False, with_counts=True)
        stats, test, owners, sizes = data
        fit = states._adapt(*data, 101, 8)
        columns = list(states._CALENDAR["plus_clock"])
        expected = []
        for j, target in enumerate(test):
            avg = np.delete(stats, j, 0).mean(axis=0)
            beta = states._coefs(avg, columns)
            prefix = stats[j]*sizes[j]
            # Now append one observation at a time. Score the current value before updating.
            scores = []
            for obs in target:
                x = obs[:-2]
                d = obs[-1]-obs[-2]
                z = x[3]
                slope = (prefix[3, -1]-prefix[3, columns]@beta)/(prefix[3, 3]+32*avg[3, 3])
                predicted = np.clip(obs[-2]+x[columns]@beta+z*slope, 0, 1)
                scores.append((obs[-1]-predicted)**2)
                prefix += np.outer(x, np.r_[x, d])
            expected.append(np.mean(scores))
        self.assertAlmostEqual(fit["mse"]["phase"], np.mean(expected), places=13)
        self.assertEqual(fit, states._adapt(*data, 101, 8))
        self.assertEqual(fit["limits"]["0.01"]["over_cent"], 0)
        self.assertAlmostEqual(fit["mse"]["limited"]+fit["limits"]["0.01"]["mean"],
                               fit["mse"]["shared"])
        self.assertAlmostEqual(fit["limits"]["full"]["mean"], fit["gains"]["shared"]["mean"])

    def test_peer_identity_and_variance_use_the_same_predictions(self):
        # Only column 3 is active. Both substitute donors lack late labels.
        stats = np.zeros((6, 11, 12))
        stats[:, 3, 3] = 1.
        stats[:3, 3, -1] = [.4, .2, -.3]
        counts = np.full(6, 32)
        held = np.zeros((1, 13))
        held[0, [3, -2, -1]] = [1., .9, .6]
        fold = np.array([0]*3+[1]*3)
        weights = np.array([[1., 1., 3., 1., 1., 1.],
                            [1e30, 1., 3., 3., 1., 4.]])
        loss = states._peer_losses(stats, [held], np.array([0]), counts, fold, weights)
        # Other-fold regression is zero. Frozen shifts are .2, .1, -.15.
        peer = (1+3*.75)/4
        random = (.4**2+3*.15**2)/4
        var = ((1-peer)**2+3*(.75-peer)**2)/4
        for values in loss[:, 0]:
            np.testing.assert_allclose(values, [.4**2, .3**2, (peer-.6)**2, .1**2, random, var])
            self.assertAlmostEqual(values[4]-values[2], values[5])
        stats[0, 3, -1] = -.1
        new = states._peer_losses(stats, [held], np.array([0]), counts, fold, weights)
        self.assertFalse(np.allclose(new[:, :, 0], loss[:, :, 0]))
        np.testing.assert_equal(new[:, :, [1, 2, 4, 5]], loss[:, :, [1, 2, 4, 5]])

    def test_identity_comparison_excludes_evaluation_labels(self):
        rng = np.random.default_rng(512)
        series = [[(i/5, float(rng.random()), i//5, i >= 15)
                   for i in range(15+j)] for j in range(11)]
        a = states._slot_design(series, 5, "recorded", False, with_counts=True)
        b = states._exchange(*a, 432, 17)
        self.assertEqual((b["people"], b["donors"], b["folds"]), (10, 11, 5))
        self.assertAlmostEqual(b["gains"]["random"]["mean"]-b["gains"]["pooled"]["mean"],
                               b["peer_variance"])
        self.assertEqual(b["gains"]["pooled"]["refit"]["draws"], 17)
        self.assertEqual(b["gains"]["shared"]["splits"]["total"], 20)
        self.assertEqual(b, states._exchange(*a, 432, 17))
        fold = np.arange(11) % 5
        weights = np.ones((1, 11))
        first = states._peer_losses(*a, fold, weights)
        a[1][-1][:, -1] = 0.
        second = states._peer_losses(*a, fold, weights)
        np.testing.assert_equal(first[:, :-1], second[:, :-1])
        self.assertNotEqual(first[0, -1, 0], second[0, -1, 0])
        self.assertEqual(first[0, -1, 5], second[0, -1, 5])

    def test_exchange_requires_other_people_in_both_sets(self):
        seq = [(i, .25, i, i >= 5) for i in range(8)]
        a = states._slot_design([seq]*3, 2, "recorded", False, with_counts=True)
        self.assertEqual(states._exchange(*a, 500, 0), {"available": False})
        a = states._slot_design([seq]*4, 2, "recorded", False, with_counts=True)
        same = states._exchange(*a, 500, 0)
        self.assertEqual(same["folds"], 2)
        self.assertEqual(same["peer_variance"], 0.)
        self.assertEqual(same["gains"]["pooled"]["ties"], 4)
        self.assertNotIn("refit", same["gains"]["pooled"])

    def test_no_phase_signal_produces_no_changes(self):
        seq = [(i, .5, i, i >= 5) for i in range(10)]
        data = states._slot_design([seq]*4, 4, "recorded", False, with_counts=True)
        z = states._adapt(*data, 105, 2)
        self.assertEqual(set(z["mse"].values()), {0.})
        self.assertEqual(z["limits"]["0.01"]["same"], 4)
        self.assertIsNone(z["limits"]["0.01"]["retained"])

    def test_limited_stream_resets_only_between_people(self):
        base = np.array([.2]*4)
        alt = np.array([.5]*4)
        seen = np.array([0., 0., 0., 1.])
        preds = states._limited(base, alt, seen, [2, 2], .01)
        self.assertAlmostEqual(preds[0], np.sqrt(.05))
        np.testing.assert_allclose(preds, [preds[0], .2, preds[0], .2], atol=1e-13)

    def test_zero_phase_cannot_acquire_large_coefficients(self):
        past = [(float(j), v) for j, v in enumerate([.21, .79, .5, .02, .37, .5])]
        _, fields = states._features(past, 7.)
        self.assertEqual(fields[3], 0.)
        self.assertEqual(fields[6], 0.)
        # A tiny residual due solely to floating-point centering cannot represent a clock.
        b = states._rms_ridge(np.diag([1., 1e-29]), np.array([.55, 1e-15]))
        np.testing.assert_allclose(b, [.55/1.05, 0.], atol=1e-12)
        coeffs = states.transfer(_groups(_sample()), _week_fixture(), 0)
        self.assertEqual(coeffs["long_to_week"]["parameters"]["both"][-1], 0.)

    def test_recorded_rank_and_eight_hour_boundary(self):
        seq = [(0, .1, 1, False), (2/24, .2, 1, False), (4/24, None, 1, False),
               (5/24, .3, 1, False), (13/24, .4, 1, False), (14/24, .5, 2, True)]
        def ranks(rule):
            return [v[2] for v in states._ranked(seq, 4, rule)]
        self.assertEqual(ranks("recorded"), [0, 1, 2, 3, 4, 0])
        self.assertEqual(ranks("cap"), [0, 1, 2, 3, 0])
        self.assertEqual(ranks("gap"), [0, 1, 2, 3, 0, 1])
        with self.assertRaises(ValueError):
            ranks("unknown")
        with self.assertRaises(ValueError):
            list(states._ranked(seq[::-1], 4, "recorded"))

    def test_missing_questions_count_only_as_position(self):
        seq = [(0, .2, 1, False), (.1, .8, 1, False), (1, .4, 2, False),
               (1.1, 1., 2, False), (2, None, 3, True), (2.1, .9, 3, True)]
        _, test, _ = states._slot_design([seq]*2, 4, "recorded", False)
        row, = test[0]
        self.assertAlmostEqual(row[8], -1/3)
        self.assertAlmostEqual(row[-2], .6)
        self.assertAlmostEqual(row[10], (.8-(.2+.8+.4)/3)/2)
        self.assertAlmostEqual(row[-1], .9)

    def test_frozen_reports_cannot_affect_later_features(self):
        a = [(j/3, j/15, j//3, j >= 7) for j in range(12)]
        b = list(a)
        b[7] = (a[7][0], 1., a[7][2], True)
        for freeze in (False, True):
            design, x, own = states._slot_design([a, b], 3, "recorded", freeze)
            np.testing.assert_equal(design[0], design[1])
            np.testing.assert_equal(x[0][0, :-1], x[1][0, :-1])
            self.assertEqual(np.array_equal(x[0][1:, :-1], x[1][1:, :-1]), freeze)
            np.testing.assert_equal(own, [0, 1])

    def test_every_copy_of_target_is_excluded(self):
        rng = np.random.default_rng(77)
        rows = rng.normal(size=(5, 9, 7))
        stats = np.stack([x[:, :-1].T@x/len(x) for x in rows])
        columns, w, ids = (0, 2, 4), np.array([0, 5, 2, 1, 4]), np.array([3, 1, 4])
        coefficients = states._leave_fit(stats, ids, columns, w)
        for j, owner in enumerate(ids):
            keep = np.arange(len(w)) != owner
            other = np.repeat(stats[keep], w[keep], axis=0)
            actual = states._coefs(other.mean(axis=0), columns)
            np.testing.assert_allclose(actual, coefficients[j], atol=1e-12)
            # A very large own matrix must have no influence, even by rounding.
            large = stats.copy()
            large[owner] *= 1e20
            check = states._leave_fit(large, ids[[j]], columns, w)
            np.testing.assert_array_equal(check[0], coefficients[j])
        np.testing.assert_equal(states._leave_fit(stats, ids, columns, w*0), 0)

    def test_schedule_controls_match_original_forecasts(self):
        a, b = _groups(_sample()), _week_fixture()
        old = states.transfer(a, b, 0)
        report = states.schedule(a, b, 9)
        for key, factor in (("long_to_week", 10000), ("week_to_long", 36)):
            fresh = report["recorded"][key]
            self.assertEqual(fresh["refit"]["draws"], 9)
            for src, dst in (("mean", "mean"), ("phase", "both"), ("recent", "recent")):
                self.assertAlmostEqual(fresh["mse"][src]*factor, old[key]["mse"][dst])
        for name, panel in report["within_study"].items():
            r = panel["gains"]["within-plus_clock"]
            self.assertAlmostEqual(r["mean"], panel["mse"]["within"]-panel["mse"]["plus_clock"])
            self.assertEqual(r["better"]+r["worse"]+r["same"], panel["people"])
        json.dumps(report, allow_nan=False)
        with self.assertRaises(ValueError):
            states.schedule(a, b, 1)

    def test_same_minute_and_reverse_keyed_items(self):
        import hashlib
        from unittest.mock import patch
        table = (b"id\tdate\thour\tminute\ttalkative\toutgoing\tquiet\tshy\n"
                 b"p\t2024-01-04\t9\t31\tNA\t3\tNA\t2\n"
                 b"p\t2024-01-01\t9\t31\t5\tNA\t1\tNA\n"
                 b"p\t2024-01-01\t9\t31\t1\tNA\tNA\t5\n")
        with self.assertRaises(ValueError):
            list(states._beck_rows(table))
        with patch.object(states, "BECK_SHA", hashlib.sha256(table).hexdigest()):
            seq, = states._beck_rows(table)
        self.assertEqual(seq[0][2], (3., None, 1., 5.))
        self.assertEqual(seq[1][1], 4)
        records = [[(d, d+1, seq[0][2]) for d in range(12)]]
        for name, value in (("quiet", 1.), ("shy", 0.), ("talkative", .5)):
            series, = states._item_series(records, name, 7, 9)
            self.assertEqual(series[-1], (8, value, 9, True))
            self.assertFalse(series[6][-1])
            self.assertTrue(series[7][-1])
        self.assertEqual(list(states._item_series(records, "outgoing", 7, 14)), [])

    def test_item_study_absent_and_constant_scores(self):
        data = [[(j, j+1, (3., 4., 2., 5.)) for j in range(33)] for _ in range(4)]
        # An early-only donor. No late reports, no contribution to the after-28 test mean.
        data.append(data[0][:24])
        report = states.item_study(data, 4)
        for name in states.BECK_ITEMS:
            item = report["after28"][name]
            self.assertEqual(item["people"], 4)
            self.assertEqual(item["donors"], 5)
            np.testing.assert_equal(list(item["mse"].values()), [0.]*10)
        self.assertEqual(report["week2"]["talkative"]["predictions"], 35)
        with self.assertRaises(ValueError):
            states.item_study(data, -1)
        json.dumps(report, allow_nan=False)


class BudgetTests(unittest.TestCase):
    def test_delay_and_missing(self):
        b = states.ErrorBudget(.04)
        t, p = b.issue(0, 1)
        self.assertAlmostEqual(p, .2)
        u, q = b.issue(1, 0)
        self.assertAlmostEqual(q, 1.)
        b.settle(u, None)
        with self.assertRaises(ValueError):
            b.settle(t, -1)
        b.settle(t, 1.)
        self.assertAlmostEqual(b.remaining, .4)
        with self.assertRaises(KeyError):
            b.settle(t, 1.)
        _, r = b.issue(.5, .6)
        self.assertEqual(r, .6)

    def test_endpoints_and_zero(self):
        for a in (0., .03, .5, .99, 1.):
            for d in (0., .03, .5, .99, 1.):
                self.assertEqual(states.ErrorBudget(0).issue(a, d)[1], a)
                self.assertEqual(states.ErrorBudget(2).issue(a, d)[1], d)
                for c in (.001, .01, .15):
                    ledger = states.ErrorBudget(c)
                    _, p = ledger.issue(a, d)
                    self.assertTrue(min(a, d) <= p <= max(a, d))
                    worst = max((p-y)**2-(a-y)**2 for y in (0., 1.))
                    self.assertLessEqual(worst, c+1e-14)
                    if abs(p-d) > 1e-13:
                        self.assertAlmostEqual(worst, c)
                    self.assertAlmostEqual(ledger.remaining+worst, c)

    def test_all_short_answer_paths(self):
        from itertools import product

        for y in product((0., .5, 1.), repeat=4):
            for delays in ((0, 1, 2, 3), (3, 1, 0, 2)):
                ledger = states.ErrorBudget(.01)
                tickets, excess = [], 0.
                for a, d, r in zip((.15, .7, .5, .94), (.5, .22, .9, .67), y):
                    t, p = ledger.issue(a, d)
                    tickets.append(t)
                    excess += (p-r)**2-(a-r)**2
                    self.assertLessEqual(excess, .01+1e-14)
                for i in delays:
                    ledger.settle(tickets[i], y[i])
                self.assertAlmostEqual(ledger.remaining, .01-excess)

    def test_invalid_amounts(self):
        for limit in (-1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                states.ErrorBudget(limit)
        a = states.ErrorBudget(1.)
        for label in (-.01, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                a.issue(label, .1)
            with self.assertRaises(ValueError):
                a.issue(.1, label)
        self.assertEqual(a.remaining, 1.)


if __name__ == "__main__":
    unittest.main()
