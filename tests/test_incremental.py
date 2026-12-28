import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import incremental as v


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class AccessCosts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1337)
        self.old = self.rng.choice([-1., 1.], size=(150, 3))
        self.stream = self.rng.choice([-1., 1.], size=(300, 3))

    def test_each_head_measures_a_different_mistake(self):
        g = np.array([[.002, -.001, .0011, .003]])
        y = v.targets(g)
        np.testing.assert_allclose(y[0, 2, 0], [0., .00015])
        np.testing.assert_allclose(y[0, 2, 1], [.0001, 0.])
        self.assertFalse((y.prod(-1) > 0.).any())
        np.testing.assert_allclose(y[..., 0]-y[..., 1], g[..., None]-[.00125, .001])

    def test_suspension_restore_and_staying_off(self):
        a = np.array([[1, 0, 1, 1, 0, 0]], bool)
        g = np.array([[.004, .002, .001, -.001, -.001, .004]])
        scores = v.targets(g[:, 1:])
        stat = v.mistakes(g, a, scores)
        self.assertEqual(sum(s["count"] for s in stat.values()), 5)
        for k, amount in zip(("suspend", "restore", "continue", "remain_off"),
                             (.001, .00025, .002, .00275)):
            self.assertEqual(stat[k]["errors"], 1)
            self.assertAlmostEqual(stat[k]["cost"], amount/6)
            self.assertAlmostEqual(stat[k]["predicted"], amount/6)
        np.testing.assert_allclose(v.payoff(g, a),
                                   [[.003, -.0001, -.00035, -.0021, -.0001, -.0001]])
        self.assertAlmostEqual(v.payoff(g, a, False).sum(), .00075)

    def test_tie_goes_off_and_recovery_threshold_depends_on_previous_action(self):
        pred = v.signed(np.array([[0., .00015, .00035, .00015, -.001]]))
        np.testing.assert_array_equal(v.decide(pred), [[1, 0, 0, 1, 1, 0]])
        np.testing.assert_array_equal(v.decide(pred, forbid_restart=True), [[1, 0, 0, 0, 0, 0]])
        with self.assertRaises(ValueError):
            v.decide(-np.ones((1, 5, 2, 2)))

    def test_no_future_or_unbought_profile_score_in_decision(self):
        x = v.signals(self.old, self.stream)
        c = self.stream.copy()
        c[150:] *= -1.
        z = v.signals(self.old, c)
        np.testing.assert_array_equal(x[:6], z[:6])
        dev = self.rng.normal(size=(12, 11, x.shape[1]))
        g = self.rng.normal(0., .002, (12, 12))
        f = v.fit(dev, g)
        pair = np.stack([x, z])
        p, _ = v.estimate(pair, np.array([.001, .001]), f)
        np.testing.assert_allclose(p[0, :6], p[1, :6], rtol=0., atol=1e-12)
        self.assertTrue((p >= 0.).all())
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_array_equal(v.decide(p)[0, :7], v.decide(p)[1, :7])
        with self.assertRaises(ValueError):
            v.estimate(pair, np.ones((2, 12)), f)

    def test_first_half_equal_to_legacy_replay_and_no_reset(self):
        design = v.l.designs(self.old, ("linked",))["linked"]
        p = {"linked": np.zeros(design.shape[-1])}
        x, z = v.replay(p, [(self.old, self.stream)], ("linked",))
        self.assertEqual(x.shape[:2], (1, 11))
        _, early = v.l.panel(p, self.old[None], self.stream[None, :150], ("linked",))
        loss, g = z["linked"]
        self.assertAlmostEqual(loss[0, :6].mean(), early["linked"][0][0])
        np.testing.assert_allclose(g[0, :6], early["linked"][1][0, :, 3])
        full = v.l.designs(self.stream, ("linked",))["linked"]
        prob = v.ts.forecast(full, self.stream[:, 0], np.zeros((1, 13)))
        step_loss = v.ts.score(prob[0], self.stream[:, 0])
        np.testing.assert_allclose(loss[0], step_loss.reshape(-1, 25).mean(1), atol=1e-9)

    def test_cutoff_only_uses_training_outcomes(self):
        self.assertEqual(v.choose_cut(np.full((4, 6), .0009)), 0)
        self.assertEqual(v.choose_cut(np.tile([.003, .004, -.001, .001], (3, 1))), 2)
        self.assertEqual(v.choose_cut(np.full((4, 6), .002)), 6)

    def test_summed_regret_reconciles_with_chosen_payoffs(self):
        g = self.rng.normal(.001, .003, (7, 12))
        a = self.rng.random(g.shape) < .5
        a[:, 0] = True
        observed = v.mistakes(g, a, v.targets(g[:, 1:]))
        best = np.maximum(0., g[:, 1:]-v.READ-v.RESUME*~a[:, :-1])
        actual = v.payoff(g, a, False)[:, 1:]
        self.assertAlmostEqual(sum(q["cost"] for q in observed.values()),
                               (best-actual).sum()/g.size)

    def test_bad_shapes_and_missingness(self):
        with self.assertRaises(ValueError):
            v.signals(self.old, self.stream[:-1])
        with self.assertRaises(ValueError):
            v.payoff(np.zeros((1, 6)), np.zeros((1, 6)))
        with self.assertRaises(ValueError):
            v.payoff(np.full((1, 6), np.nan), np.ones((1, 6), bool))
