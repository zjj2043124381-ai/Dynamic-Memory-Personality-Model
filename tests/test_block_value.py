import io
import unittest
import zipfile

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import block_value as b


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class BlockValue(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(941)
        self.rows = self.rng.choice([-1., 1.], size=(150, 3))

    def test_gate_cannot_see_next_block_or_its_first_target(self):
        a, c = self.rows, self.rows.copy()
        info = b.information(a, c)
        c[50:] *= -1.
        np.testing.assert_array_equal(info[:3], b.information(a, c)[:3])
        self.assertEqual(info[0, 1], 1)
        with self.assertRaises(ValueError):
            b.information(a, c[1:])

    def test_same_experts_and_clock_as_original(self):
        d = b.designs(self.rows)
        for k, target in b.ts.before(self.rows).items():
            np.testing.assert_allclose(d[k], target)
        future = self.rows.copy()
        future[14:] *= -1
        other = b.designs(future)
        for k in b.MODELS:
            np.testing.assert_allclose(d[k][:15], other[k][:15])

    def test_disjoint_profile_deviations(self):
        x = b.designs(self.rows)["linked"]
        common = self.rng.normal(size=x.shape[1])
        p = b.profiles(common, x, self.rows[:, 0])
        np.testing.assert_allclose(p[0], common)
        np.testing.assert_allclose(p[1]+p[2]-common, p[3])
        np.testing.assert_allclose((p[1]-common)*(p[2]-common), 0.)
        np.testing.assert_array_equal(p[2, [0, 1, 4]], common[[0, 1, 4]])

    def test_exhaustion_not_reset_to_full_budget_each_block(self):
        p = self.rng.uniform(.00001, .99999, (4, b.STEPS))
        y = self.rows[:, 0]
        _, g = b.protected(p, y)
        np.testing.assert_array_equal(g[:, 0], 0.)
        self.assertLessEqual(-g.min()*b.BLOCK, b.LIMIT+1.e-10)
        self.assertLessEqual(-g.min(1).sum()*b.BLOCK, np.log(4/3)+1.e-10)
        np.testing.assert_allclose(g, b.protected(1.-p, -y)[1], atol=1.e-10)
        with self.assertRaises(ValueError):
            b.protected(p[:3], y)

    def test_per_outcome_safety_and_independent_weight_rule(self):
        p = self.rng.uniform(.01, .99, (4, b.STEPS))
        y = self.rows[:, 0]
        _, g = b.protected(p, y)
        for i in range(b.B):
            budget = np.full(4, b.LIMIT)
            for t in range(i*b.BLOCK, (i+1)*b.BLOCK):
                ref = p[0, t]
                weight = b.ts.v.retention_weight(ref, p[:, t], budget, .5)
                q = ref+weight*(p[:, t]-ref)
                for label in (-1, 1):
                    self.assertTrue(np.all(b.ts.score(q, label)-b.ts.score(ref, label) <= budget/2.+1e-10))
                budget += b.ts.score(ref, y[t])-b.ts.score(q, y[t])
                budget = np.maximum(0., budget)
            np.testing.assert_allclose((budget-b.LIMIT)/b.BLOCK, g[i], atol=1.e-10)

    def test_gate_charged_even_if_nobody_opens(self):
        gross = np.zeros((4, b.B, 4))
        action = b.route(gross)
        np.testing.assert_array_equal(action, 0)
        y, d = b.report(gross, action, b.METER)
        np.testing.assert_allclose(y, -b.METER)
        self.assertEqual(d["counts"], [24, 0, 0, 0])
        gross[..., 2] = .001
        self.assertTrue((b.route(gross) == 2).all())
        with self.assertRaises(ValueError):
            b.report(gross, action+4, 0.)

    def test_distinct_participants_for_training_and_calibration(self):
        x = self.rng.normal(size=(12, b.B, 4))
        g = self.rng.normal(size=(12, b.B, 4))*.02
        cal = np.arange(12) % 3 == 0
        f = b.estimate(x, g, cal)
        with self.assertRaises(ValueError):
            b.estimate(x, g, cal & False)
        g[cal] += .025
        f2 = b.estimate(x, g, cal)
        for a, c in zip(f[0], f2[0]):
            for u, v in zip(a[0][3]["n128"], c[0][3]["n128"]):
                np.testing.assert_array_equal(u, v)
        for method in ("n128", "linear"):
            s = b.predict(x[:2], f, method)
            np.testing.assert_allclose(b.predict(x[:1], f, method), s[:1], atol=1e-12)
            np.testing.assert_allclose((b.predict(x[:2], f2, method)-s)[..., 1:], .025, atol=1e-10)

    def test_shared_randomness_before_intervention(self):
        history, streams = b.synthetic(4)
        self.assertEqual(history.shape, (4, 150, 3))
        for outcome in streams.values():
            np.testing.assert_array_equal(outcome[:, :50], streams["same"][:, :50])
            np.testing.assert_array_equal(b.information(history[0], outcome[0])[:3],
                                          b.information(history[0], streams["same"][0])[:3])
        self.assertFalse(np.array_equal(streams["map"], streams["same"]))

    def test_wrong_archive_fails_closed(self):
        z = io.BytesIO()
        with zipfile.ZipFile(z, "w") as file:
            file.writestr("a/data/other", "other")
        with self.assertRaisesRegex(ValueError, "pinned"):
            b.slow(z.getvalue())

    def test_only_withhold_the_conflicting_component(self):
        pred = np.tile([0., .04, .03, .055], (5, 1))
        flags = np.array([0, 1, 2, 3, 0])
        np.testing.assert_array_equal(b.suspend(pred, flags), [3, 2, 1, 0, 3])
        np.testing.assert_array_equal(b.suspend(pred, flags, whole=True), [3, 0, 0, 0, 3])
        with self.assertRaises(ValueError):
            b.suspend(pred, flags+1)

    def test_pause_can_expire_without_deletion(self):
        old = np.ones((1, 150, 3))
        new = old.copy()
        new[0, 50:75, 1] = -1.
        np.testing.assert_array_equal(b.conflict(old, new), [[0, 0, 0, 2, 2, 0]])
        new[0, 50:75, 0] = -1.
        np.testing.assert_array_equal(b.conflict(old, new), [[0, 0, 0, 1, 1, 0]])
        np.testing.assert_array_equal(old, 1.)

    def test_repricing_can_reverse_apparent_gain(self):
        # Only the cheaper single-component fee makes these decisions profitable.
        gross = np.zeros((4, 6, 4))
        gross[:, :, 3] = .003
        gross[:, :, 1] = .0028
        actions = np.ones((4, 6), dtype=int)
        d = b.billing(gross, actions)
        self.assertAlmostEqual(d["mean_fee"], .0006)
        self.assertAlmostEqual(d["gross_vs_both"][0], -.0002)
        self.assertAlmostEqual(d["saving_vs_both"][0], .0004)
        self.assertAlmostEqual(d["break_even_screen"], .0003)
        self.assertAlmostEqual(d["flat_vs_both"][0], -.0003)
        actions[0] = 0
        actions[2] = 3
        new = b.billing(gross, actions)
        y = b.report(gross, actions, b.METER)[0]
        ref = b.report(gross, np.full_like(actions, 3), 0.)[0]
        self.assertAlmostEqual((y-ref).mean(), new["gross_vs_both"][0]+new["saving_vs_both"][0])
        self.assertAlmostEqual(new["flat_vs_both"][0],
                               (b.pick(gross, actions)-.001*(actions > 0)-.0001).mean()-ref.mean())
