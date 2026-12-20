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
        scores = rep._candidate_scores(rep.features(self.seq), self.seq, fit)
        direct = rep.per_person(scores["trial_norm"]-scores["arm_raw"], self.seq)
        np.testing.assert_allclose(direct, diffs["primary"], atol=1.e-14)
        for name in scores:
            np.testing.assert_allclose(rep.per_person(scores[name], self.seq), costs[name])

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

    def test_unordered_history_is_the_average_over_older_permutations(self):
        import itertools

        seq = self.seq
        tail = rep._bag_tail(seq)
        np.testing.assert_array_equal(tail[:, :2], 0.)
        for j in range(4):
            for t in range(2, 8):
                expected = np.zeros(len(rep.RATES))
                for arm in (1, 2):
                    pay = seq.reward[j, :t][seq.action[j, :t] == arm][:-1]
                    if not len(pay):
                        continue
                    w = (1.-np.asarray(rep.RATES))[:, None]**np.arange(len(pay))
                    permutations = np.array(list(itertools.permutations(pay)))
                    expected += (2*arm-3)*(w @ permutations.mean(axis=0))
                np.testing.assert_allclose(expected, tail[j, t], atol=1.e-14)

    def test_history_count_and_recent_reward_have_different_roles(self):
        s = np.ones((1, 24), dtype=int)
        a = np.full_like(s, 2)
        r = s.copy()
        r[0, 0] = -1
        before = rep.sequences(s, a, r)
        r[0, [0, 1]] = r[0, [1, 0]]
        changed = rep.sequences(s, a, r)
        # At index three the most recent reward and the preceding multiset coincide.
        np.testing.assert_array_equal(rep._bag_tail(before)[:, 3], rep._bag_tail(changed)[:, 3])
        idx = next(rep.columns("older_arm"))[-1]
        f = rep.features(before)
        g = rep.features(changed)
        self.assertNotAlmostEqual(f[0, 3, idx], g[0, 3, idx])
        r[0, 2] = -1
        other = rep.sequences(s, a, r)
        np.testing.assert_array_equal(rep._bag_tail(changed)[:, 3], rep._bag_tail(other)[:, 3])
        self.assertNotEqual(rep.features(other)[0, 3, 5], g[0, 3, 5])

    def test_late_loss_is_not_always_bounded_by_log_two(self):
        probs = np.full((2, 1, 24), .5)
        probs[:, 0, 11:13] = [[.9, .1], [.1, .9]]
        position = np.arange(1, 25)[None]
        losses = -np.log(probs)
        for reset in (False, True):
            route = rep._mixtures(losses, position, reset)["anchored"]
            baseline = losses[1].copy()
            if reset:
                baseline[:, :12] = 0.
            info = rep._cumulative_diagnostics(route, baseline, position)
            self.assertAlmostEqual(np.exp(-route[0, 12]), .7 if reset else 29/90)
            self.assertAlmostEqual(info["late"], np.log(9/7 if reset else 81/29))
            self.assertEqual(info["late_above_log2"], int(not reset))
            self.assertLess(info["full"], np.log(2))

    def test_reset_uses_slots_not_valid_choice_count(self):
        rng = np.random.default_rng(903)
        losses = rng.uniform(.03, 2., (2, 1, 24))
        slots = np.r_[3, 9, 13, 16, 23, np.zeros(19, int)][None]
        pre = rep._mixtures(losses, slots, False)
        late = rep._mixtures(losses, slots, True)
        losses[:, :, :2] = 2.5
        altered = rep._mixtures(losses, slots, True)
        for name in late:
            np.testing.assert_array_equal(late[name], altered[name])
            np.testing.assert_array_equal(late[name][0, :2], 0.)
            np.testing.assert_array_equal(late[name][0, 5:], 0.)
            self.assertAlmostEqual(late[name][0, 2], pre["fixed_75"][0, 2])
        self.assertNotAlmostEqual(late["anchored"][0, 2], pre["anchored"][0, 2])

    def test_online_estimates_within_context_and_softening_identity(self):
        locked = rep.fit(self.seq)
        x = rep.features(self.seq)
        cp = rep._candidate_scores(x, self.seq, locked)
        gaps, risks = rep._online_comparisons(self.seq, cp)
        for key, entry in risks.items():
            self.assertLessEqual(entry["full"], np.log(2.)+1.e-12)
            if key.endswith("_reset"):
                self.assertEqual(entry["late_above_log2"], 0)
        for prefix in ("choice_", "history_"):
            np.testing.assert_allclose(gaps[prefix+"warm_fixed_75"],
                                       gaps[prefix+"reset_fixed_75"])
        good = self.seq.position > 0
        bag = rep._bag_tail(self.seq)
        coef = rep._tail_fit(x[good], (self.seq.action[good] == 2).astype(float),
                             bag[good], locked["older_arm"])
        actual = rep._order_comparisons(self.seq, x, bag, coef, cp)
        original = rep.per_person(cp["recent"]-cp["older_arm"], self.seq)
        self.assertGreaterEqual(actual["history_diversity"].min(), -1.e-13)
        np.testing.assert_allclose(.25*original+actual["history_diversity"],
                                   gaps["history_warm_fixed_75"], atol=1.e-14)
        for k in cp:
            cp[k][2:, :] = 3.3
        second = rep._online_comparisons(self.seq, cp)[0]
        for name in gaps:
            self.assertAlmostEqual(gaps[name][0], second[name][0])
        scores = np.stack((cp["older_arm"], cp["recent"]))
        all_rows = rep._mixtures(scores, self.seq.position, False)
        row_only = rep._mixtures(scores[:, :1], self.seq.position[:1], False)
        for key in all_rows:
            np.testing.assert_allclose(all_rows[key][0], row_only[key][0])

    def test_online_report_and_resample_fields(self):
        samples = {key: self.seq for key in rep.FILES}
        report = rep.study(samples, draws=7)
        refit = rep.refit(samples, 3)
        self.assertIn("bag_refit", report["rates"])
        self.assertEqual(sum(refit["rate_counts"]["bag_refit"]), 3)
        for name in ("history_bag_refit_gap", "history_project_gap", "history_warm_anchored",
                     "choice_warm_vs_recent", "choice_reset_vs_single", "order_alone"):
            point = report["equal_samples"][name]["mean"]
            for key in report["test"]:
                self.assertAlmostEqual(report["test"][key]["online"]["contrasts"][name]["mean"],
                                       point)
                self.assertEqual(len(refit["online_ci95"][name][key]), 2)
            self.assertTrue(np.isfinite(refit["online_ci95"][name]["equal_samples"]).all())
