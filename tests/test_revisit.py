import unittest
from io import BytesIO
from unittest.mock import patch
import zipfile

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import revisit as v
    from dmpm import reversal as r


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class RevisitTests(unittest.TestCase):
    def test_visits_align_and_holdout_stays_out(self):
        raw = BytesIO()
        with zipfile.ZipFile(raw, "w") as z:
            for i in reversed(range(40)):
                for day in (2, 1):
                    name = f"RL_retest_OSF_v3/data/raw_data_files/OPVOL_41_{i}_d{day}_9_WS.mat"
                    z.writestr(name, bytes((i, day)))
        data = raw.getvalue()
        with patch.object(r.Path, "read_bytes", return_value=data), \
                patch.object(r, "DIGEST", r.hashlib.sha256(data).hexdigest()), \
                patch.object(r, "decode", side_effect=lambda x: x), \
                patch.object(r, "loadmat", side_effect=lambda f, **kw: list(f.read())):
            first = r.load_panel(".")
            second = r.load_panel(".", revisit=True)
            other = r.load_panel(".", test=True)
            history = r.load_panel(".", holdout_history=True)
            np.testing.assert_array_equal(history[:, 0], other[:, 0])
            self.assertEqual(history[:, 1].sum(), 16)
            with self.assertRaises(ValueError):
                r.load_panel(".", test=True, holdout_history=True)
            np.testing.assert_array_equal(first[:, 0], second[:, 0])
            self.assertEqual((first[:, 1].sum(), second[:, 1].sum()), (24, 48))
            self.assertFalse(set(first[:, 0]) & set(other[:, 0]))
            with self.assertRaises(ValueError):
                r.load_panel(".", test=True, revisit=True)

    def test_identity_and_pairing_cost(self):
        a = np.array([[.1, .2, .3], [.7, .5, .1]])
        net, matched = v.contrasts(a, .02)
        np.testing.assert_allclose(net, [.18, -.42])
        np.testing.assert_allclose(matched, [.1, .2])
        np.testing.assert_allclose(v.contrasts(a, .8)[1], matched)
        with self.assertRaises(ValueError):
            v.contrasts(a[:, :2])

    def test_missing_slots_are_not_paid_or_scored(self):
        s = np.arange(12.).reshape(2, 3, 2)
        mask = np.array([[False, True, False], [True, False, True]])
        np.testing.assert_array_equal(v.reduce_trials(s, mask), [[2, 3], [8, 9]])
        with self.assertRaises(ValueError):
            v.reduce_trials(s, mask & False)

    def test_same_history_no_gain(self):
        s = np.full((6, 7), .5)
        net, paired = v.contrasts(s)
        np.testing.assert_allclose(net, -v.COST)
        np.testing.assert_array_equal(paired, 0.)
        self.assertEqual(v.diagnostics(s)["p"], 1.)
        self.assertAlmostEqual(v.report(s)["gross"], 0.)

    def test_leave_two_is_scoring_sensitivity(self):
        s = np.zeros((4, 5))
        s[:, -1] = [1, 3, 2, 4]
        self.assertAlmostEqual(v.diagnostics(s)["net_drop_two_min"], 1.5-v.COST)

    def test_no_target_leak_in_cold_or_warm_fit(self):
        rng = np.random.default_rng(134)
        x = rng.normal(size=(4, 160, 3))
        y = rng.choice([-1., 1.], size=(4, 160))
        group, profiles = v.fit_profiles(x, y)
        for warm, cut in ((False, 0), (True, 80)):
            after = y.copy()
            after[:, cut+27:] *= -1
            a, _ = v.replay(x, y, group, profiles, warm)
            b, _ = v.replay(x, after, group, profiles, warm)
            np.testing.assert_array_equal(a[:, :27], b[:, :27])
            self.assertFalse(np.array_equal(a[:, 27:], b[:, 27:]))

    def test_current_outcome_does_not_enter_current_state(self):
        rows = np.random.default_rng(13).choice([-1., 1.], size=(4, 160, 3))
        c, h = r.design(rows)
        rows[:, 70:, :2] *= -1
        d, j = r.design(rows)
        np.testing.assert_array_equal(c[:, :71], d[:, :71])
        for key in v.MODELS:
            np.testing.assert_array_equal(h[key][:, :71], j[key][:, :71])

    def test_donor_permutation_is_only_a_column_change(self):
        rng = np.random.default_rng(63)
        x = rng.normal(size=(4, 160, 3))
        y = rng.choice([-1., 1.], size=(4, 160))
        common, profiles = v.fit_profiles(x, y)
        for warm in (False, True):
            a, _ = v.replay(x, y, common, profiles, warm)
            b, _ = v.replay(x, y, common, profiles[::-1], warm)
            np.testing.assert_allclose(a[:, :, [3, 2, 1, 0, 4]], b)

    def test_program_end_to_end(self):
        rng = np.random.default_rng(19)
        a, b = rng.choice([-1., 1.], size=(2, 4, 160, 3))
        b[2, 79:81, :2] = 0
        result = v.evaluate(a, b)
        self.assertEqual(result["valid"], [319, 319])
        self.assertIn("linked_memory_warm", result)
        with self.assertRaises(ValueError):
            v.evaluate(a, b[1:])
        with self.assertRaises(ValueError):
            v.fit_profiles(a, np.zeros(a.shape[:2]))

    def test_pathwise_guarantee_even_for_broken_profile(self):
        bad = np.array([[.02, 13., 13.]]*160)
        ok = np.ones(160, dtype=bool)
        loss, weights = v.mix_losses(bad, ok)
        np.testing.assert_array_equal(weights[0].round(8), v.PRIOR)
        self.assertLess(weights[-1, 1], 1e-12)
        self.assertAlmostEqual((loss-bad[:, 0]).sum(), np.log(4/3))
        self.assertTrue(np.all(np.cumsum(loss-bad[:, 0]) <= np.log(4/3)+1e-9))

    def test_missing_does_not_update_mixture(self):
        a = np.array([[.2, .6, .8], [.5, .5, .2], [.3, .4, .9]])
        m = np.array([True, False, True])
        z, w = v.mix_losses(a, m)
        self.assertEqual(z[1], 0.)
        np.testing.assert_allclose(w[1], w[2])
        expected = v.PRIOR*np.exp(-a[0])
        np.testing.assert_allclose(w[2], expected/expected.sum())
        with self.assertRaises(ValueError):
            v.mix_losses(a, np.ones(3))

    def test_forecasts_combine_probabilities_before_observing_choice(self):
        rng = np.random.default_rng(911)
        a = rng.uniform(.01, 4., size=(2, 160, 3))
        m = rng.uniform(size=(2, 160)) > .1
        loss, ws = v.mix_losses(a, m)
        for j, row in enumerate(a):
            prior = v.PRIOR.copy()
            for i, scores in enumerate(row):
                np.testing.assert_allclose(ws[j, i], prior, atol=1e-11)
                if m[j, i]:
                    likelihood = np.exp(-scores)
                    self.assertAlmostEqual(loss[j, i], -np.log(prior @ likelihood))
                    prior = prior * likelihood
                    prior /= prior.sum()

    def test_online_no_lookahead(self):
        rng = np.random.default_rng(32)
        x = rng.normal(size=(30, 5))
        p = rng.normal(size=(5, 5))
        y = rng.choice([-1., 1.], size=30)
        a = v.online_row(x, y, p)
        np.testing.assert_allclose(a[:, 0], r.nll(y[0], p@x[0]))
        y[12:] *= -1
        b = v.online_row(x, y, p)
        np.testing.assert_array_equal(a[:, :12], b[:, :12])
        np.testing.assert_allclose(np.exp(-a[:, 12])+np.exp(-b[:, 12]), 1.)

    def test_cost_even_for_missed_response_and_wrong_masks(self):
        loss = np.ones((4, 5, 160))*.5
        loss[:, :, 32:112] = 0.
        data = v.protected_summary(loss)
        self.assertAlmostEqual(data["mix"]["net"], -.002)
        self.assertAlmostEqual(data["mix"]["worst_total"], -.16)
        self.assertAlmostEqual(data["matched"], 0.)
        self.assertAlmostEqual(data["personal_weight"][0], .25)
        self.assertAlmostEqual(data["personal_weight"][2], .125)
        loss[0, 0, 4] = 0.
        with self.assertRaises(ValueError):
            v.protected_summary(loss)

    def test_worst_case_constraint_both_responses_and_saturation(self):
        p = np.array([.2, .3, .4, .9, .99])
        q = np.array([.2, .1, .6, .1, .999])
        b = .05
        for fraction in (.5, 1.):
            w = v.retention_weight(p, q, b, fraction)
            mix = p+w*(q-p)
            ratio = np.minimum(mix/p, (1-mix)/(1-p))
            self.assertTrue((np.log(ratio) >= -fraction*b-1e-10).all())
            np.testing.assert_allclose(np.log(ratio[w<1.]), -fraction*b)
            np.testing.assert_allclose(w, v.retention_weight(1-p, 1-q, b, fraction))
        self.assertEqual(v.retention_weight(.3, .7, 0., 1.), 0.)
        self.assertEqual(v.retention_weight(.2, .2, 0., 1.), 1.)
        for args in [(0, .5, .1, .5), (.5, .5, -.1, 1.), (.5, .5, .1, 1.1)]:
            with self.assertRaises(ValueError):
                v.retention_weight(*args)

    def test_guard_does_not_see_current_answer(self):
        rng = np.random.default_rng(410)
        p, q = rng.uniform(.001, .999, size=(2, 6, 160))
        y = rng.choice([-1, 1], size=p.shape)
        y[:, 12] = 0
        for f in (.5, 1.):
            loss, w = v.guarded_path(p, q, y, f)
            other = y.copy()
            other[:, 20:] *= -1
            _, z = v.guarded_path(p, q, other, f)
            np.testing.assert_array_equal(w[:, :21], z[:, :21])
            self.assertTrue((loss[:, 12] == 0.).all())
            gain = -np.log(np.where(y > 0, p, np.where(y < 0, 1-p, 1))) - loss
            self.assertTrue((gain.cumsum(1) >= np.log(.75)-1e-10).all())

    def test_guard_compares_at_fixed_cost_and_denominator(self):
        p = np.full((4, 2, 160), .25)
        y = np.ones((4, 160))
        y[:, ::2] = 0.
        got = v.guarded_summary(p, y)
        for value in got.values():
            self.assertAlmostEqual(value["net"], -.002)
            self.assertEqual(value["wins"], 0)
            self.assertAlmostEqual(value["fee_limit"], 0.)

    def test_current_choice_cannot_change_its_forecast(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(30, 3))
        y = rng.choice([-1., 1.], size=30)
        priors = rng.normal(size=(2, 3))
        p = v.online_row(x, y, priors, probabilities=True)
        y[8:] = 0
        q = v.online_row(x, y, priors, probabilities=True)
        np.testing.assert_array_equal(p[:, :9], q[:, :9])
