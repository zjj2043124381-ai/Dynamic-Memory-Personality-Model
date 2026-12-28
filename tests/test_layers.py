import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import layers as l


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class LayerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2912)
        self.rows = self.rng.choice([-1., 1.], size=(150, 3))

    def test_learned_transition_by_hand(self):
        rows = np.array([[1, 1, 1], [-1, -1, -1], [1, 1, -1]], float)
        plan, sw = l.planning(rows)
        alpha = 2./(np.array(l.ts.r.WIDTHS)+2.)
        np.testing.assert_allclose(plan[0], 0.)
        np.testing.assert_allclose(plan[1], .5*alpha**2)
        np.testing.assert_allclose(plan[2], 2*alpha**2)
        np.testing.assert_allclose(sw[1], 1/12.)
        np.testing.assert_allclose(sw[2], [1/6.]+[1/3.]*5)

    def test_state_relabeling_and_action_relabeling(self):
        original = l.planning(self.rows)
        for changed, sign in (([-1, 1, 1], -1), ([1, -1, 1], 1), ([1, 1, -1], -1)):
            for new, old in zip(l.planning(self.rows*changed), original):
                np.testing.assert_allclose(new, sign*old, atol=1.e-13)

    def test_identical_cues_and_no_contemporaneous_leak(self):
        x = l.designs(self.rows)
        changed = self.rows.copy()
        changed[50:] *= [-1., -1., 1.]
        z = l.designs(changed)
        self.assertEqual(set(x), set(l.MODELS))
        for k in x:
            self.assertEqual(x[k].shape, (150, 13))
            np.testing.assert_array_equal(x[k][:, :7], x["Q"][:, :7])
            np.testing.assert_array_equal(x[k][:51], z[k][:51])

    def test_recent_expert_past_only_and_original_exact(self):
        y = self.rows[:, 0]
        x = l.designs(self.rows)["linked"]
        priors = l.b.profiles(np.zeros(13), x, -y)
        p = l.forecasts(x, y, priors)
        np.testing.assert_array_equal(p[:4], l.ts.forecast(x, y, priors))
        np.testing.assert_array_equal(p[4:, :25], p[:4, :25])
        changed = y.copy()
        changed[75:] *= -1.
        np.testing.assert_array_equal(p[:, :76], l.forecasts(x, changed, priors)[:, :76])
        beta = l.ts.r.ridge(x[50:75], y[50:75], priors[0], 5.)
        np.testing.assert_allclose(2*p[4:, 75]-p[:4, 75], l.expit(x[75] @ beta))

    def test_mask_cost_and_no_fake_recovery(self):
        x = np.zeros((1, 6, 8))
        x[0, :, 4] = .00026
        x[0, 1, 3] = .01
        x[0, 3, 1] = .01
        a = l.choose(x)
        np.testing.assert_array_equal(a, [[0, 3, 4, 1, 4, 4]])
        np.testing.assert_array_equal(l.choose(x, 3), [[0, 3, 0, 1, 0, 0]])
        self.assertEqual(l.activity(a)["H"], dict(used=2, drops=2, returns=1))
        self.assertEqual(l.activity(a)["E"]["returns"], 0)
        self.assertAlmostEqual(l.gains(x, a, .0001)[0, 1], .0089)
        with self.assertRaises(ValueError):
            l.gains(x, a+4*(a == 0), .0001)

    def test_all_routes_keep_shared_log_loss_budget(self):
        p = self.rng.uniform(.01, .99, (8, 150))
        y = self.rows[:, 0]
        _, g = l.b.protected(p, y)
        np.testing.assert_array_equal(g[:, :4], l.b.protected(p[:4], y)[1])
        self.assertGreaterEqual(float(g.min()*25), -l.b.LIMIT-1e-12)
        self.assertGreaterEqual(float(g.min(1).sum()*25), np.log(.75)-1e-12)

    def test_gate_training_not_changed_by_evaluation_batch(self):
        x = self.rng.normal(size=(8, 6, 4))
        g = self.rng.uniform(-.001, .002, (8, 6, 8))
        g[..., 0] = 0.
        g[:, 0, 4:] = g[:, 0, :4]
        f = l.b.estimate(x, g, np.arange(8) % 4 == 3, fee=l.FEE)
        pred, arms = l.policies(x, f)
        np.testing.assert_allclose(l.policies(x[:1], f)[0], pred[:1], atol=1e-12)
        for a, _ in arms.values():
            self.assertFalse((a[:, 0] & 4).any())
        for bit, name in zip(l.BITS, "HER"):
            self.assertFalse((arms["no"+name][0] & bit).any())

    def test_invalid_route_and_event_rejected(self):
        with self.assertRaises(ValueError):
            l.choose(np.zeros((6, 4)))
        with self.assertRaises(ValueError):
            l.planning(np.zeros((1, 3)))
        with self.assertRaises(ValueError):
            l.choose(np.full((6, 8), np.nan))
