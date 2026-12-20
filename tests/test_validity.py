"""Synthetic checks for the two self-report comparisons. No survey data needed."""

import itertools
import json
import unittest
from datetime import date
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import validity as v


@unittest.skipIf(np is None, "optional NumPy dependency")
class ValidityTests(unittest.TestCase):
    def test_hashes_checked(self):
        with patch.object(v.Path, "read_bytes", return_value=b"unknown release"):
            for filename in v.FILES:
                with self.assertRaisesRegex(ValueError, "original release"):
                    v._read(".", filename)

    def test_dates_are_calendar_days(self):
        first = date(2023, 3, 31)
        dates = v._dates(["03/31/2023 11:53PM", "04/02/2023 1:22AM"])
        self.assertEqual(dates, [first, date(2023, 4, 2)])
        means = v._daily([(dates[1], [5]), (first, [2]), (first, [4])])
        self.assertEqual(sorted(means), [0, 2])
        self.assertEqual(means[0].item(), 3)
        for ds in (["01/02/2022"], ["13/02/2022", "02/13/2022"]):
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                v._dates(ds)

    def test_consent_and_quality_are_necessary(self):
        a = {"consent": 1, "data.quality.1": 4, "data.quality.2": 2}
        b = {"data.quality.3": 5, "data.quality.4": 4, "data.quality.5": 1}
        self.assertTrue(v._allow(a, b))
        for field in a:
            self.assertFalse(v._allow(dict(a, **{field: None}), b))
        for other in [None, {"data.quality.5": 2}, {"data.quality.5": None},
                      {"data.quality.3": 2, "data.quality.4": 5}]:
            self.assertFalse(v._allow(a, b | other if other else None))

    def test_form_join_and_item_keying(self):
        row = {t+".p": i+1 for i, t in enumerate("EACNO")}
        row.update({t+".m": 2 for t in "EACNO"})
        pre = [dict(row, id=i, consent=1, **{"data.quality.1": 4, "data.quality.2": 2})
               for i in (1, 2, 3)]
        post = [{"id": i, "data.quality.3": 5, "data.quality.4": 4,
                 "data.quality.5": 1 if i != 2 else 2} for i in (3, 2, 1)]
        raw = {k.lower(): val for k, val in row.items()}
        observations = [dict(raw, id=i, **{"start.date": f"04/{d}/2022"})
                        for i in (1, 2, 3) for d in range(13, 18)]
        observations[-1]["a.m"] = None
        x, y, days, counts = v._cohort(pre, observations, post)
        self.assertEqual(counts["people"], 1)
        self.assertEqual(counts["reports"], 5)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(y[0, :, 1], [6]*5)
        self.assertEqual(days[0][0][3], 5)
        with self.assertRaisesRegex(ValueError, "one record"):
            v._cohort(pre+pre, observations, post)

    def test_recorded_time_and_negative_neuroticism(self):
        data = (b"ID,EXT,AGR,CON,NEU,OPE,ResponseTime\n"
                b"1,3,2,3,1,2,2022-03-12 23:58:00 EST\n"
                b"1,3,2,3,NA,2,2022-03-13 12:02:00 EDT\n"
                b"1,3,2,3,2,2,2022-03-14 00:01:00 EDT\n")
        with patch.object(v, "_read", return_value=data):
            rows, counts = v.read_chung(".")
        self.assertEqual(counts, dict(people=1, reports=2))
        self.assertEqual(sorted(rows[0]), [0, 2])
        self.assertEqual(rows[0][0][3], -1)

    def test_row_and_column_rivals_both_count_with_either_sign(self):
        m = np.eye(5)
        m[0, 3], m[2, 1] = -.9, .25
        expected = [.9, .25, .25, .9, 0.]
        np.testing.assert_allclose(np.max(abs(v._rivals(m)), axis=-1), expected)

    def test_same_item_and_crossed_item_not_interchangeable(self):
        scores = np.asarray(list(itertools.product((-1., 1.), repeat=10))).reshape(-1, 5, 2)
        result = v._convergence(scores, scores[:, :, ::-1])
        np.testing.assert_allclose(result["same"], 1.)
        np.testing.assert_allclose(result["matched"], 0., atol=1e-14)
        np.testing.assert_allclose(result["crossed"], 1.)
        np.testing.assert_allclose(result["gap"], 1.)

    def test_static_noise_alone_improves_retest(self):
        # All sign patterns: one fixed intercept plus six independent day errors.
        x = np.asarray(list(itertools.product((-1., 1.), repeat=7)))
        panels = np.repeat((x[:, :1] + x[:, 1:])[:, :, None], 5, axis=-1)
        score = v._temporal(panels)
        for k, value in [("daily", .5), ("three", .75), ("gain", .25),
                         ("matched_excess", 0.), ("static_residual", 0.)]:
            np.testing.assert_allclose(score[k], value, atol=1e-14)

    def test_six_dates_same_people(self):
        rng = np.random.default_rng(412)
        days = [dict(zip(v._DAYS, row)) for row in rng.normal(size=(21, 6, 5))]
        days[-1][3] = days[-1].pop(2)
        self.assertIn("reason", v.retest(days[1:], 42, 10))
        a = v.retest(days, 42, 10)
        self.assertEqual(a["complete"], 20)
        b = v.retest(days[:-1], 42, 10)
        self.assertEqual(a["ci95"], b["ci95"])

    def test_retest_pairs_agree_with_manual_correlations(self):
        days = np.random.default_rng(90).normal(size=(31, 6, 5))
        result = v._temporal(days)
        grid = np.array([[[np.corrcoef(days[:, i, d], days[:, j, d])[0, 1]
                           for j in (3, 4, 5)] for i in (0, 1, 2)] for d in range(5)])
        np.testing.assert_allclose(result["day_pairs"], np.diagonal(grid, axis1=1, axis2=2).T)
        for d, a in enumerate(grid):
            self.assertAlmostEqual(result["unequal_days"][d], (a.sum()-a.trace())/6)

    def test_reselect_rivals_inside_person_resampling(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(26, 5, 2))
        y = x/2 + rng.normal(size=x.shape)
        out = v.convergence(x, y, 75)
        gaps = []
        for ids in np.random.default_rng(out["seed"]).integers(0, len(x), (75, len(x))):
            pair = np.column_stack([x[ids].mean(-1), y[ids].mean(-1)])
            m = np.corrcoef(pair.T)[:5, 5:]
            gaps.append([m[i, i]-max(abs(m[j, k]) for j in range(5) for k in range(5)
                                     if i in (j, k) and j != k) for i in range(5)])
        np.testing.assert_allclose(out["ci95"]["gap"], np.percentile(gaps, [2.5, 97.5], axis=0).T)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_reject_constant_inputs_bad_draws_or_bad_shapes(self):
        a = np.ones((21, 5, 2))
        b = np.random.default_rng(95).normal(size=a.shape)
        for x, y, draws in [(a, a, 3), (b, b, 1), (a, a[:5], 3), (b, b, True)]:
            with self.assertRaises(ValueError):
                v.convergence(x, y, draws)

    def test_forecast_is_locked_before_future_answers(self):
        rng = np.random.default_rng(51)
        train, test = rng.normal(size=(2, 23, 6, 5))
        w = np.full((1, 23), 1/23)
        one = v._profile_batch(train, test, w, w, details=True)
        test[:, 3:] += 3
        two = v._profile_batch(train, test, w, w, details=True)
        self.assertEqual(one["beta"], two["beta"])
        self.assertNotEqual(one["mse"], two["mse"])
        self.assertEqual(one["outside"], two["outside"])

    def test_profile_slopes_recover_linear_day_effects(self):
        rng = np.random.default_rng(52)
        x = rng.normal(size=(80, 3, 5))
        future = rng.normal(size=(33, 3, 5))
        coef = np.array([[.6, -.3, .8], [.1, .2, .4]])
        offset = rng.normal(size=5)

        def truth(a):
            overall = a.mean(axis=2, keepdims=True)
            return (offset + (overall*coef[0, :, None]).sum(axis=1)
                    + ((a-overall)*coef[1, :, None]).sum(axis=1))

        w = np.full((1, 80), 1/80)
        pred, alt, betas = v._profile_predictions(x, truth(x), w, future)
        np.testing.assert_allclose(betas["ordered"][0], coef, atol=1e-13)
        np.testing.assert_allclose(pred["ordered"][0], truth(future), atol=1e-13)
        np.testing.assert_allclose(pred["reversed"][0], truth(future[:, ::-1]), atol=1e-13)
        self.assertEqual(len(alt), 6)
        self.assertGreater(np.mean([(p-truth(future))**2 for p in alt]), 0)

    def test_same_history_can_be_relabelled_without_changing_its_distribution(self):
        rng = np.random.default_rng(53)
        x = rng.normal(size=(40, 3, 5))
        y = x[:, 0]-x[:, 1]+x[:, 2]/3
        w = np.full((1, len(x)), 1/len(x))
        a = v._profile_predictions(x, y, w, x)[0]
        b = v._profile_predictions(x, y, w, x[:, ::-1])[0]
        for key in ("source", "raw", "level", "mean", "sorted"):
            np.testing.assert_allclose(a[key], b[key], atol=1e-13)
        np.testing.assert_allclose(a["reversed"], b["ordered"])
        self.assertFalse(np.allclose(a["ordered"], b["ordered"]))

    def test_swaps_exclude_same_participant_copies(self):
        rng = np.random.default_rng(62)
        x, y = rng.normal(size=(2, 4, 5))
        p = np.array([[.4, .1, .5, 0.]])
        val = v._swap_gain(x, y, p).item()
        idx = [0, 0, 0, 0, 1, 2, 2, 2, 2, 2]
        pairs = [((x[j]-y[i])**2 - (x[i]-y[i])**2).mean()
                 for i in idx for j in idx if i != j]
        self.assertAlmostEqual(val, np.mean(pairs))
        parts = [v._swap_gain(a, b, p).item()
                 for a, b in zip(v._components(x), v._components(y))]
        self.assertAlmostEqual(sum(parts), val)
        with self.assertRaisesRegex(ValueError, "distinct"):
            v._swap_gain(x, y, np.eye(4)[:1])

    def test_profile_refit_has_no_time_order_advantage_on_constant_days(self):
        rng = np.random.default_rng(63)
        person = rng.uniform(-1, 1, size=(32, 5))

        def days(offset):
            return [dict.fromkeys(v._DAYS, x+offset) for x in person]

        out = v.profile_transfer(days(4), days(0), draws=14)
        self.assertFalse(out["order_pass"])
        for panel in ["to_chung", "to_kritzler"]:
            self.assertLess(out[panel]["mse"]["ordered"], 1e-20)
            self.assertGreater(out[panel]["gain"]["profile_gain"], .01)
            self.assertAlmostEqual(out[panel]["gain"]["over_mean"], 0.)
        with self.assertRaisesRegex(ValueError, "ranges"):
            v.profile_transfer(days(9), days(0), draws=3)
        self.assertIn("reason", v.profile_transfer(days(4)[:19], days(0), 3))

    def test_profile_resampling_matches_duplicating_training_rows(self):
        rng = np.random.default_rng(65)
        a = rng.normal(size=(36, 6, 5))
        b = rng.normal(size=(23, 6, 5))
        i, j = rng.integers(36, size=36), rng.integers(23, size=23)
        w = np.bincount(i, minlength=36)[None, :]/36
        u = np.bincount(j, minlength=23)[None, :]/23
        original = v._profile_batch(a, b, w, u)
        copied = v._profile_batch(a[i], b[j], np.full_like(w, 1/36), np.full_like(u, 1/23))
        for key in v._COMPARISONS:
            self.assertAlmostEqual(original[key][0], copied[key][0], places=11)
