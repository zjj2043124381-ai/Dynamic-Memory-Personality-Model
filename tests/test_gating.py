import unittest
from unittest.mock import patch

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import gating as g


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class Gating(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(777)
        self.common = np.array([.2, .6, .75, .84])
        self.old, self.now = self.rng.choice([-1., 1.], (2, 150, 3))
        self.old[:, 2] = self.old[:, 2] > 0
        self.now[:, 2] = self.now[:, 2] > 0

    def rows(self, now=None):
        return g.condition_frame(self.old, self.now if now is None else now, self.common)

    def test_legacy_action_and_protection_contract(self):
        p, y, _ = self.rows()
        _, gross, base = g.a.frame(self.old, self.now, self.common, 150)
        loss = -np.log(np.where(y[:, None], p, 1.-p))
        self.assertAlmostEqual(base, loss[:, 0].mean())
        np.testing.assert_allclose((loss[:, 0]-loss[:, 1]).reshape(6, 25).mean(1),
                                   gross, atol=1.e-14)

    def test_future_row_and_its_label_cannot_enter_probe_or_its_forecast(self):
        other = self.now.copy()
        other[25:, 2] = 1-other[25:, 2]
        other[26:, :2] *= -1
        a, b = [g.panel([self.rows(z)]) for z in (self.now, other)]
        np.testing.assert_array_equal(a[0][:, :26], b[0][:, :26])
        x, _, f = g.evidence(a)
        z, _, h = g.evidence(b)
        np.testing.assert_array_equal(f, h)
        np.testing.assert_array_equal(x[:, 0], z[:, 0])
        self.assertGreater(np.abs(x-z).max(), 0.)

    def test_no_action_lookahead(self):
        old, now = self.rng.choice([-1., 1.], (2, 150, 3))
        models = ("linked", "Q", "MB", "window")
        prior = {k: np.zeros(x.shape[1]) for k, x in g.v.l.designs(old, models).items()}
        altered = now.copy()
        altered[62:] *= -1
        def run(z):
            return dict(g.action_frames(prior, old, z, models))
        before, after = run(now), run(altered)
        for k in models:
            np.testing.assert_array_equal(before[k][2][:63], after[k][2][:63])
            np.testing.assert_allclose(before[k][0][:63], after[k][0][:63], atol=1.e-13)

    def test_mixture_matches_entire_trajectory_product(self):
        y = self.rng.uniform(.01, .99, (17, 125, 2))
        a = np.array([.8, .2])
        q, w = g.mixture(y, a)
        ll = np.log(q).sum(1)
        np.testing.assert_allclose(ll, np.logaddexp.reduce(np.log(a)+np.log(y).sum(1), axis=1))
        np.testing.assert_allclose(w[:, 0], np.tile(a, (len(y), 1)))
        self.assertTrue((ll >= np.log(y[:, :, 0]).sum(1)+np.log(.8)-1.e-12).all())

    def test_arbitrarily_bad_alternative_saturates_bound(self):
        y = np.broadcast_to([.99, .01], (1, 125, 2))
        q, _ = g.mixture(y, [.8, .2])
        self.assertAlmostEqual(np.log(.99/q).sum(), -np.log(.8))

    def test_constant_mixer_and_costs(self):
        data = g.panel([self.rows()]*8)
        with patch.object(g, "STEPS", 2), patch.object(g, "SEEDS", (1,)):
            pay, mix, const, _ = g.fitted(data, data)
            np.testing.assert_allclose(mix.sum(2), 1.)
            np.testing.assert_allclose(const, np.broadcast_to(const[0, 0], pay.shape))
            loss, info = g.evaluate(data, data)
        for name, v in info["costs"].items():
            self.assertAlmostEqual(loss[name].mean(), sum(v.values()))
        self.assertAlmostEqual(info["costs"]["guard"]["read"], g.a.READ)
        self.assertAlmostEqual(info["costs"]["gate"]["work"],
                               (1+5*info["continued"]/8)*g.a.CHECK/6)
        self.assertEqual(len(g.fixed_menu(data)), 25)

    def test_no_profit_on_identical_channels_and_strict_threshold(self):
        data = g.panel([(np.full((150, 5), .6), np.ones(150), np.zeros(150, int))]*8)
        pay = np.full((8, 125, 5), .6)
        w = np.full(pay.shape, .2)
        with patch.object(g, "fitted", return_value=(pay, w, w, [np.zeros(8)]*2)):
            loss, info = g.evaluate(data, data)
        self.assertEqual(info["continued"], 0)
        self.assertEqual(info["fixed"], ["public", 0])
        self.assertAlmostEqual((loss["gate"]-loss["public"]).mean(), (g.a.READ+g.a.CHECK)/6)
        self.assertEqual(info["false_stop"], 0)
        self.assertIsNone(info["read_value"])

    def test_gate_fit_excludes_each_decision_owner(self):
        data = g.panel([self.rows()]*8)
        test = g.panel([self.rows()]*3)
        with patch.object(g, "mixer", wraps=g.mixer) as fit, patch.object(g, "STEPS", 1):
            g.fitted(data, test)
        calls = [tuple(len(a) for a in c.args) for c in fit.call_args_list]
        self.assertEqual(calls, [(6, 6, 2)]*4+[(8, 8, 3)]*2)

    def test_cluster_and_worst_tail_are_per_person(self):
        out = g.contrast(np.array([-1., 3., -4., 0., 2., 4., 0., 0.]), 2)
        self.assertEqual((out["people"], out["wins"], out["losses"]), (4, 2, 1))
        self.assertEqual(out["tail"], -2.)
        self.assertEqual(out["worst"], -2.)
        self.assertAlmostEqual(out["interval"][0], .5)

    def test_bad_probabilities_and_short_input(self):
        with self.assertRaises(ValueError):
            g.protect(np.zeros((150, 4)), np.zeros(150))
        with self.assertRaises(ValueError):
            g.condition_frame(self.old[:-1], self.now, self.common)
        with self.assertRaises(ValueError):
            g.mixture(np.full((1, 5, 2), .6), [.6, .6])
        with self.assertRaises(ValueError):
            g.contrast(np.ones(7), 2)
        with self.assertRaises(ValueError):
            g.fitted(g.panel([self.rows()]*3), g.panel([self.rows()]))

    def test_wider_grid_matches_three_previous_strengths(self):
        grid, old = g.widened([(self.old, self.now)], self.common, "condition")
        np.testing.assert_allclose(grid[0][:, :, :4], old[0][:, :, [0, 4, 2, 3]])
        x, _ = g.expanded_inputs(*grid)
        coarse, _ = g.expanded_inputs(*grid, contextual=False)
        np.testing.assert_array_equal(x[:, :, :coarse.shape[2]], coarse)
        other = self.now.copy()
        other[41:, 2] = 1-other[41:, 2]
        changed, _ = g.widened([(self.old, other)], self.common, "condition")
        np.testing.assert_array_equal(x[:, :42], g.expanded_inputs(*changed)[0][:, :42])

    def test_all_arms_charge_even_when_no_read_fixed_is_best(self):
        frames = [(np.full((150, 5), .75), np.ones(150), np.zeros(150, int))]*4
        original = g.panel(frames)
        wide = (np.full((4, 150, 7), .75), *original[1:])
        with patch.object(g, "STEPS", 1):
            loss, info = g.expanded((wide, original), (wide, original), include_ablations=True)
        self.assertEqual(info["strength"], 0.)
        self.assertAlmostEqual(info["bound"], -np.log(.8)/150+g.a.READ+g.a.CHECK)
        for key in ("network", "guard", "coarse", "static", "sequence"):
            np.testing.assert_allclose(loss[key]-loss["anchor"], g.a.READ+g.a.CHECK)

    def test_dynamic_rivals_use_the_same_predictors(self):
        data = g.widened([(self.old, self.now)]*4, self.common, "condition")
        with patch.object(g, "STEPS", 1):
            x, _ = g.expanded(data, data, include_ablations=True)
            y, _ = g.expanded(data, data, include_ablations=False)
        self.assertEqual(set(y), {"anchor", "network", "guard"})
        for k in y:
            np.testing.assert_allclose(y[k], x[k])
        for percent in (5, 10, 40):
            allowance = -np.log1p(-percent/100)/150+g.a.CHECK+g.a.READ
            self.assertTrue(np.all(x["mass"+str(percent)]-x["anchor"] <= allowance))

    def test_switching_labels_after_the_probe_keeps_the_same_gate(self):
        train = g.panel([self.rows()]*8)
        other = self.now.copy()
        other[25:, 2] = 1-other[25:, 2]
        test = g.panel([self.rows(), self.rows(other)])
        with patch.object(g, "STEPS", 2):
            pay, weights, _, (pred, conf) = g.fitted(train, test)
        self.assertEqual(pred[0], pred[1])
        self.assertEqual(conf[0], conf[1])
        np.testing.assert_allclose(weights[0, 0], weights[1, 0])
        self.assertFalse(np.array_equal(pay[0], pay[1]))

    def test_paid_path_and_protected_predictor_match(self):
        data = g.widened([(self.old, self.now)]*8, self.common, "condition")
        with patch.object(g, "STEPS", 1):
            loss, _ = g.expanded(data, data, include_ablations=False)
            gain = g.paid_path(data[0], data[0])[:, :, 0]
            self.assertEqual(g.heldout_path(data[0]).shape, (8, 150, 3))
        reference = g.fixed_menu(data[1])[0, 0]
        np.testing.assert_allclose(reference-gain.mean(1), loss["guard"])

    def test_no_features_from_unpaid_future(self):
        history = np.full((8, 150, 3), -.01)
        target = np.full((4, 150, 3), -.01)
        target[:, 25:] = np.nan
        times = g.stopping_times(history, target)
        for end in times.values():
            np.testing.assert_array_equal(end, np.full(4, 25))
        with self.assertRaises(ValueError):
            g.stop_report(history, target, 1)

    def test_one_check_when_stopping_and_five_if_never_stopping(self):
        for sign, checks in ((-1., 1), (1., 5)):
            path = np.full((8, 150, 3), sign*.002)
            for d in g.stop_report(path, path, 2).values():
                self.assertAlmostEqual(d["charge"], checks*g.a.CHECK/6)
                self.assertEqual(d["skipped_blocks"], 40 if sign < 0 else 0)
                self.assertAlmostEqual(d["always"]["interval"][0],
                                       d["avoided"]-d["missed"]-d["charge"])
                self.assertAlmostEqual(d["fifty"]["interval"][0],
                                       (.002/6 if sign < 0 else .002*4/6)-d["charge"])

    def test_midtrajectory_exit_has_no_second_chance_to_peek(self):
        path = np.full((8, 150, 3), .002)
        path[:, 50:75, 0] = -.01
        first = g.stopping_times(path, path)["past"]
        np.testing.assert_array_equal(first, np.full(8, 75))
        changed = path.copy()
        changed[:, 75:, 0] = 9.
        np.testing.assert_array_equal(first, g.stopping_times(path, changed)["past"])
        self.assertEqual(g.stop_report(path, changed, 2)["past"]["errors"], 8)
        with self.assertRaises(ValueError):
            g.past_only(path[:, :60])
