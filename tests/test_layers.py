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

    def test_two_blocks_same_axis_same_sign(self):
        x = np.zeros((4, 6, 26))
        x[:, 1:3, 14] = .5
        x[0, 2, 14] = -.5
        x[1, 2, 14:16] = [0., .5]
        x[2, 1:3, 17] = -.5
        x[3, 1:3, 14] = .4
        f = l.confirms(x)
        np.testing.assert_array_equal(f[:, 2], [0, 0, 3, 1])
        np.testing.assert_array_equal(np.delete(f, 2, axis=1), 0)
        pred = np.zeros((4, 6, 8))
        pred[..., 4:] = .01
        a, cost = l.responsive(x, pred)["confirmed"]
        np.testing.assert_array_equal(a[:, 2], [3, 3, 4, 6])
        np.testing.assert_array_equal(a[:, 3:], 3)
        self.assertAlmostEqual(cost.sum(), .0004)
        x[:, 3:] = self.rng.normal(size=(4, 3, 26))
        np.testing.assert_array_equal(l.confirms(x)[:, :3], f[:, :3])

    def test_relative_values_use_the_right_reference(self):
        x = self.rng.normal(size=(8, 6, 26))
        g = np.broadcast_to(np.arange(8)*.001, (8, 6, 8)).copy()
        g[:, 0, 4:] = g[:, 0, :4]
        v = l.paired_values(x, g, np.arange(8) % 4 == 3, x)
        np.testing.assert_array_equal(v[..., 3], 0)
        np.testing.assert_allclose(v[..., 0], -.003, atol=1e-10)
        np.testing.assert_allclose(v[..., 2], -.001, atol=1e-10)

    def test_confirmed_route_needs_increment_greater_than_fee(self):
        x = np.zeros((1, 6, 26))
        x[:, 1:4, 17] = .8
        p = np.zeros((1, 6, 8))
        p[:, 2, 5] = l.FEE[4]
        p[:, 3, 5] = l.FEE[4]+.01
        a, fee = l.responsive(x, p)["confirmed"]
        np.testing.assert_array_equal(a, [[3, 3, 1, 5, 3, 3]])
        result = l.switches(p, a, fee)
        self.assertAlmostEqual(result["matched_R"], .01/6)
        self.assertAlmostEqual(result["full"], result["net"]-.001/6)

    def test_stacked_owner_scores_match_separate_replays(self):
        x = l.designs(self.rows)["linked"]
        y = self.rows[:, 0]
        owners = np.stack([l.b.profiles(np.zeros(13), x, z) for z in (y, -y)])
        together = l.forecasts(x, y, owners)
        self.assertEqual(together.shape, (2, 8, 150))
        for i in range(2):
            np.testing.assert_allclose(together[i], l.forecasts(x, y, owners[i]),
                                       rtol=0., atol=1e-9)
        np.testing.assert_allclose(together[0, [0, 4]], together[1, [0, 4]], atol=1e-10)
        self.assertGreater(np.abs(together[0, 3]-together[1, 3]).max(), .01)
        owners[1, 0, 0] += .1
        with self.assertRaises(ValueError):
            l.forecasts(x, y, owners)

    def test_wrong_owner_requires_exchangeable_strata_with_alternatives(self):
        with self.assertRaises(ValueError):
            l.owner_test(np.zeros((2, 2, 150, 3)), np.array([0, 1]),
                         None, None, None, None, "net")

    def test_expert_cells_preserve_original_and_held_masks(self):
        x = l.designs(self.rows)["linked"]
        y = self.rows[:, 0]
        priors = l.b.profiles(np.zeros(13), x, -y)
        p = l.forecasts(x, y, priors)
        a = np.array([3, 7, 6, 5, 0, 3])
        cells = l.expert_cells(x, y, p[:4], priors, a)
        full = l.b.protected(p, y)[1]
        np.testing.assert_allclose(cells[:, 1], l.b.pick(full, a), atol=1e-12)
        np.testing.assert_allclose(cells[:, 0], l.b.pick(full, a & 3), atol=1e-12)
        # At trial 26, the short history is the whole preceding history.
        np.testing.assert_allclose(cells[1, 1:3], cells[1, 3:5])
        np.testing.assert_allclose(np.ptp(cells[[0, 4, 5]], axis=1), 0., atol=1e-12)
        with self.assertRaises(ValueError):
            l.expert_cells(x, y, p[:4], priors, a | 4)

    def test_no_profile_means_no_prior_difference(self):
        x = l.designs(self.rows)["Q"]
        y = self.rows[:, 0]
        ps = l.b.profiles(np.zeros(13), x, -y)
        p = l.forecasts(x, y, ps)
        g = l.expert_cells(x, y, p[:4], ps, np.array([0, 4, 4, 4, 4, 4]))
        np.testing.assert_allclose(g[:, 1], g[:, 2], atol=1e-12)
        np.testing.assert_allclose(g[:, 3], g[:, 4], atol=1e-12)
