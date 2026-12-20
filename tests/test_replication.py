"""Public replication tested on made-up trajectories only."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import bandit, replication as rep


@unittest.skipIf(np is None, "optional NumPy dependency")
class ReplicationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4430)
        self.state = np.tile([1, 2], (5, 24))
        self.a = rng.integers(1, 3, self.state.shape)
        self.r = 2*rng.integers(0, 2, self.a.shape) - 1
        self.seq = rep.sequences(self.state, self.a, self.r)

    def test_digest_before_parser(self):
        for name in rep.FILES:
            with self.assertRaisesRegex(ValueError, "unexpected version"):
                rep.read_file(name, b"not a public release")

    def test_shape_and_reward_validation(self):
        with self.assertRaises(ValueError):
            rep.sequences(self.state, self.a[:, 1:], self.r)
        with self.assertRaises(ValueError):
            rep.sequences(self.state*0, self.a, self.r)
        self.r[0, 6] = 0
        with self.assertRaises(ValueError):
            rep.sequences(self.state, self.a, self.r)

    def test_missing_does_not_move_the_evaluation_cut(self):
        a = self.a.astype(float)
        a[0, [0, 2, 22, 24]] = [1.5, 0, 5, 7]
        z = rep.sequences(self.state, a, self.r)
        self.assertEqual(z.position[0, :10].tolist(), list(range(3, 12))+[14])
        self.assertEqual(int((z.position[0] > 12).sum()), 11)
        self.assertEqual(z.position[0, -4:].tolist(), [0]*4)
        # First observed choice has no history and cannot see its own reward.
        f = rep.features(z)
        self.assertFalse(f[0, 0].any())
        self.assertEqual(f[0, 1, 1], (2*self.a[0, 4]-3)*self.r[0, 4])

    def test_signed_arithmetic_on_unsigned_inputs(self):
        z = rep.sequences(self.state, self.a.astype(np.uint8), self.r)
        self.assertTrue(np.issubdtype(z.action.dtype, np.signedinteger))
        np.testing.assert_array_equal(rep.features(z), rep.features(self.seq))

    def test_context_and_future_isolation(self):
        before = rep.features(self.seq)
        a, r = self.a.copy(), self.r.copy()
        a[0, 20] = 3 - a[0, 20]
        r[0, 20] *= -1
        after = rep.features(rep.sequences(self.state, a, r))
        np.testing.assert_array_equal(before[1:], after[1:])
        np.testing.assert_array_equal(before[0, :11], after[0, :11])
        self.assertNotEqual(before[0, 11, 0], after[0, 11, 0])

    def test_action_recoding_preserves_scores_even_one_pair_at_a_time(self):
        lock = rep.fit(self.seq)
        a = self.a.copy()
        a[0, ::2] = 3-a[0, ::2]
        shuffled = rep.sequences(self.state, a, self.r)
        initial, recoded = rep.evaluate(self.seq, lock), rep.evaluate(shuffled, lock)
        for left, right in zip(initial, recoded):
            for k, v in left.items():
                np.testing.assert_allclose(v, right[k], atol=1e-13)

    def test_both_clock_formulas(self):
        f = rep.features(self.seq)
        for model in ("trial_norm", "arm_raw"):
            for rate, col in zip(rep.RATES, rep.columns(model)):
                a = self.seq.action[0, :14]
                r = self.seq.reward[0, :14]
                if model == "trial_norm":
                    w = (1-rate) ** np.arange(len(r), 0, -1)
                    target = np.sum(w * (2*a-3) * r) / (1+w.sum())
                else:
                    target = 0
                    for side in (1, 2):
                        hist = r[a == side][::-1]
                        target += (2*side-3)*rate*(hist@(1-rate)**np.arange(len(hist)))
                self.assertAlmostEqual(f[0, 14, col[-1]], target, places=13)

    def test_fit_constrained_gradient(self):
        x = np.arange(12, dtype=float)[None, :, None] / 4
        y = (x[:, :, 0] > 1).astype(float)
        _, b, w, g = bandit._solve(x, y, intercepts=False)
        self.assertEqual(b[0], 0.)
        self.assertLess(g, 1e-8)
        residual = y-bandit._prob(x@w)
        self.assertAlmostEqual(float((residual*x[:, :, 0]).sum()), w[0], places=7)
        self.assertGreater(abs(float(residual.sum())), .01)

    def test_aggregation_and_refit_shortcut(self):
        fit = rep.fit(self.seq)
        costs, _ = rep.evaluate(self.seq, fit)
        diffs = rep.differences(costs)
        np.testing.assert_allclose(diffs["clock"]+diffs["denominator"], diffs["primary"], atol=1e-14)
        np.testing.assert_allclose(rep._late_gap(rep._late(self.seq), fit), diffs["primary"], atol=1e-14)

    def test_equal_people_not_equal_pairs(self):
        a = self.a.copy()
        a[0, 29:] = 0
        seq = rep.sequences(self.state, a, self.r)
        # Dropouts in the first person's later opportunities must not lower their weight.
        vals = np.broadcast_to(seq.owner[:, None] + 1., seq.position.shape)
        np.testing.assert_array_equal(rep.per_person(vals, seq), np.arange(1., 6.))
        a[0, 24:] = 0
        with self.assertRaises(ValueError):
            rep.per_person(vals, rep.sequences(self.state, a, self.r))

    def test_refit_is_deterministic_and_validates_count(self):
        samples = {key: self.seq for key in rep.FILES}
        for bad in (0, 1, True, 1.5):
            with self.assertRaises(ValueError):
                rep.refit(samples, bad)
        b = rep.refit(samples, 3)
        self.assertEqual(b, rep.refit(samples, 3))
        for row in b["rate_counts"].values():
            self.assertEqual(sum(row), 3)
