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
