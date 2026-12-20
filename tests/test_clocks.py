import json
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import bandit, clocks as c


@unittest.skipIf(np is None, "optional NumPy dependency")
class ClockTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(81203)
        self.a = rng.integers(1, 3, (5, 2, 72))
        self.r = rng.integers(1, 100, self.a.shape)

    def test_direct_sums_and_causal_order(self):
        a, r = self.a[:, 0, :12].copy(), self.r[:, 0, :12].copy()
        grid = bandit.ALPHAS
        x = np.stack(list(c._features(a, r, grid)), axis=1)
        q = np.stack(list(bandit._features(a, r)), axis=1)
        np.testing.assert_array_equal(x[:, 0], 0.)
        np.testing.assert_array_equal(x[:, :, :2], q[:, :, :2])
        for j, alpha in enumerate(grid):
            b = 1 - alpha
            h = -1 / np.log2(b)
            cols = x[:, :, 2 + j::len(grid)]
            np.testing.assert_allclose(cols[:, :, 1], q[:, :, bandit._COLS["q", alpha][-1]])
            for i in range(len(a)):
                for t in range(1, a.shape[1]):
                    past = a[i, :t]
                    u = (2 * past - 3) * (r[i, :t] - 50) / 49
                    d = np.arange(t, 0, -1)
                    arm = np.array([(past[l:] == past[l]).sum() for l in range(t)])
                    w = alpha * b ** (np.stack((d, arm)) - 1)
                    z = w @ u
                    norm = z / (alpha / b + w.sum(axis=1))
                    expected = [*z, *norm]
                    simple = 2 ** (-d / h)
                    self.assertAlmostEqual(norm[0], simple @ u / (1 + simple.sum()))
                    for fast, slow in c._ANCHORS.values():
                        k = (2 ** (-d / (h * fast)) + 2 ** (-d / (h * slow))) / 2
                        expected.append(k @ u / (1 + k.sum()))
                    np.testing.assert_allclose(cols[i, t], expected, atol=1e-14, rtol=0)
        a[:, 5:] = 3 - a[:, 5:]
        r[:, 5:] = 1
        other = np.stack(list(c._features(a, r, grid)), axis=1)
        np.testing.assert_array_equal(x[:, :6], other[:, :6])
        self.assertFalse(np.array_equal(x[:, 6], other[:, 6]))

    def test_half_life_anchors(self):
        for name, ratio in (("dual_2", 2), ("dual_8", 8), ("dual_22_5", 22.5)):
            fast, slow = c._ANCHORS[name]
            self.assertAlmostEqual(slow / fast, ratio, places=13)
            self.assertAlmostEqual((2 ** (-1 / fast) + 2 ** (-1 / slow)) / 2, .5, places=14)
        self.assertEqual(c._ANCHORS["legacy_22_5"], (.25, 45 / 8))

    def test_training_rms_search_and_fixed_comparisons(self):
        grid = (.01, .15, .4, .95)
        observed, solve = [], bandit._solve

        def record(x, y):
            result = solve(x, y)
            observed.append((x, result[0]))
            return result

        with patch.object(bandit, "_solve", record):
            locked, diag = c._fit(self.a[:, 0], self.r[:, 0], grid)
        size = len(grid)
        count = len(c._NAMES) * size
        self.assertEqual(len(observed), 1 + 2 * count)
        self.assertEqual(diag["fits"], len(observed))
        self.assertLessEqual(diag["max_abs_gradient"], 1e-8)
        for (raw, _), (scaled, _) in zip(observed[1:1+count], observed[1+count:]):
            np.testing.assert_array_equal(raw[:, :, :2], scaled[:, :, :2])
            rms = np.linalg.norm(raw[:, :, 2]) / np.sqrt(raw.shape[0] * raw.shape[1])
            np.testing.assert_allclose(scaled[:, :, 2], raw[:, :, 2] / rms)
        for mode, offset in (("raw", 1), ("rms", 1 + count)):
            best = locked[mode]["tuned"]
            for j, name in enumerate(c._NAMES):
                start = offset + j * size
                index = np.argmin([v for _, v in observed[start:start + size]])
                self.assertEqual(best[name].index, index)
            for view, base in (("fixed_clock", "arm_raw"), ("fixed_shape", "trial_norm")):
                for fit in locked[mode][view].values():
                    self.assertEqual(fit.index, best[base].index)
                    self.assertFalse(fit.intercepts.flags.writeable or fit.slopes.flags.writeable)

    def test_report_and_no_feedback_from_future(self):
        report = c.study(self.a, self.r)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        changed = self.r.copy()
        changed[:, :, -1] = 100 - changed[:, :, -1]
        self.assertEqual(report, c.study(self.a, changed))
        changed[:, 1] = 50
        other = c.study(self.a, changed)
        for mode in ("raw", "rms"):
            for name in c._NAMES:
                for k in ("alpha", "train_rms", "divisor"):
                    self.assertEqual(report[mode]["models"][name][k], other[mode]["models"][name][k])
            for part in (report[mode], report[mode]["fixed_clock"]):
                for metric in ("log_loss", "brier"):
                    diff = {k: v[metric]["mean"] for k, v in part["paired"].items()}
                    total = diff["clock_component"] + diff["amplitude_component"]
                    expected = part["models"]["trial_norm"][metric] - part["models"]["arm_raw"][metric]
                    self.assertAlmostEqual(total, expected)
                    self.assertAlmostEqual(diff["trial_norm_minus_arm_raw"], expected)

    def test_zero_scale_ties_and_validation(self):
        a, r = self.a[:1], np.full_like(self.r[:1], 50)
        out = c.study(a, r, (.025, .1, .9))
        self.assertEqual(out["diagnostics"]["zero_rms_columns"], 24)
        for name in c._NAMES:
            model = out["rms"]["models"][name]
            self.assertEqual((model["alpha"], model["train_rms"], model["divisor"]), (.025, 0, 1))
            self.assertTrue(model["at_boundary"])
        self.assertIsNone(out["rms"]["paired"]["clock_component"]["log_loss"]["se"])
        for grid in ((), (0,), (1,), (.5, .5), (.2, .1), (.5, np.nan)):
            with self.assertRaises(ValueError):
                c.study(a, r, grid)
        for actions, rewards in ((a[:, 0], r), (a * 0, r), (a, r * np.nan)):
            with self.assertRaises(ValueError):
                c.study(actions, rewards)

    def test_matched_clock_isolation_and_q_identity(self):
        from dmpm import transfer

        actions, rewards = self.a, self.r
        public = c.transfer_check(actions, rewards, seed=transfer.SEED)
        json.dumps(public, allow_nan=False)
        base = transfer.study(actions, rewards)["with_inertia"]["models"]["personal_q"]
        for metric in ("log_loss", "brier"):
            self.assertAlmostEqual(public["raw_50"]["models"]["arm_raw"][metric],
                                   base[metric], places=11)
        for mode in ("raw_50", "rms_50", "rms_40", "rms_60"):
            row = public[mode]
            for model in row["models"].values():
                self.assertEqual(sum(model["personal_counts"]), len(actions))
            stats = row["paired"]
            diff = stats["trial_norm_minus_arm_raw"]["log_loss"]["mean"]
            self.assertAlmostEqual(diff, stats["clock_component"]["log_loss"]["mean"]
                                   + stats["amplitude_component"]["log_loss"]["mean"])
            slices = row["trial_norm_minus_arm_raw"]["strata"]
            for group in (("stay", "switch"), ("low", "neutral", "high"),
                          ("run_one", "run_two_three", "run_four_plus")):
                rows = [slices[k] for k in ("first", *group)]
                self.assertEqual(sum(d["n"] for d in rows), actions[:, 1].size)
                self.assertAlmostEqual(sum(d["contribution"] for d in rows), diff)
        changed = rewards.copy()
        changed[:, 1, -1] = 100 - changed[:, 1, -1]
        self.assertEqual(public, c.transfer_check(actions, changed, seed=transfer.SEED))

    def test_matched_clock_controls_and_prefixes(self):
        a, r = self.a[:, 0], self.r[:, 0]
        before = c._block_matrix(a, r, 50)
        after = c._block_matrix(a, r, 40)
        np.testing.assert_array_equal(before[:, :, :2], after[:, :, :2])
        self.assertGreater(abs(before - after).max(), .05)
        flip = c._block_matrix(3 - a, r, 40)
        np.testing.assert_allclose(flip, -after, atol=1e-14)
        changed = a.copy()
        changed[:, 35:] = 3 - changed[:, 35:]
        prefix = c._block_matrix(changed, r, 40)
        np.testing.assert_array_equal(prefix[:, :36], after[:, :36])
        self.assertFalse(np.array_equal(prefix[:, 36:], after[:, 36:]))

    def test_strata_are_weighted_by_all_trials(self):
        a = np.array([[1, 2, 2, 2, 2, 1], [2, 2, 1, 2, 1, 2]])
        r = np.full_like(a, 50)
        gain = np.arange(1., 13.).reshape(a.shape)
        table = c._strata(a, r, gain)
        expected = {"first": [1, 7], "stay": [3, 4, 5, 8],
                    "switch": [2, 6, 9, 10, 11, 12], "run_four_plus": [6],
                    "run_two_three": [4, 5, 9], "run_one": [2, 3, 8, 10, 11, 12]}
        for name, values in expected.items():
            self.assertEqual(table[name]["n"], len(values))
            self.assertAlmostEqual(table[name]["conditional"], np.mean(values))
            self.assertAlmostEqual(table[name]["contribution"], sum(values) / gain.size)
        self.assertEqual(table["neutral"]["n"], 10)
        self.assertIsNone(table["low"]["conditional"])
        self.assertEqual(table["high"]["contribution"], 0.)

    def test_expanded_grid_matches_the_short_grid_on_common_columns(self):
        from dmpm import older, transfer

        a, r = self.a[:, 0], self.r[:, 0]
        normal = c._block_matrix(a, r, 50)
        wide = c._block_matrix(a, r, 50, older.WIDE)
        common = [0, 1] + [2 + k*len(older.WIDE) + older.WIDE.index(v)
                           for k in range(4) for v in bandit.ALPHAS]
        np.testing.assert_allclose(normal, wide[:, :, common], atol=1e-14)
        report = c.transfer_check(self.a, self.r, seed=transfer.SEED, wide=older.WIDE)
        row = report["wide_50"]
        self.assertEqual(row["alphas"], list(older.WIDE))
        for model in row["models"].values():
            self.assertEqual(len(model["personal_counts"]), len(older.WIDE))
            self.assertEqual(sum(model["personal_counts"]), len(a))
            self.assertTrue(all(v in older.WIDE for v in model["fold_alpha"]))
        same = c.transfer_check(self.a, self.r, seed=transfer.SEED, wide=bandit.ALPHAS)
        self.assertEqual(same["wide_50"]["models"], same["rms_50"]["models"])

    def test_reference_is_a_choice_trace_and_can_be_transported(self):
        a, r = self.a, self.r
        m = c._history_pair(a, np.full_like(r, 99))
        h = c._history_pair(a, r)
        train = np.arange(len(a)) < 4
        residual, beta = c._project(h, m, train, 0.)
        np.testing.assert_allclose((residual[train, 0]*m[train, 0]).sum(axis=(0, 1)),
                                   0., atol=1e-12)
        for ref in (40., 60.):
            shift = (50.-ref)/49
            shifted = c._history_pair(a, r, ref)
            np.testing.assert_allclose(shifted, h + shift*m, atol=1e-14)
            other, coef = c._project(shifted, m, train, shift)
            np.testing.assert_allclose(other, residual, atol=1e-14)
            np.testing.assert_allclose(coef, beta+shift, atol=1e-14)

            # Express the same two coefficients in the shifted RMS basis.
            # Penalize them back in the old coordinates, including off the training sample.
            s0 = c._divisors(h[train, 0])
            s1 = c._divisors(shifted[train, 0])
            sm = c._divisors(m[train, 0])
            u, v = .4, -1.3
            u1, v1 = u*s1/s0, v - u*shift*sm/s0
            np.testing.assert_allclose(u*h/s0+v*m/sm, u1*shifted/s1+v1*m/sm, atol=1e-13)
            np.testing.assert_allclose((u1*s0/s1)**2+(v1+u1*shift*sm/s1)**2, u*u+v*v)
            self.assertFalse(np.allclose(u1*u1+v1*v1, u*u+v*v))

    def test_projection_not_affected_by_held_out_reward_or_test_block(self):
        trace = c._history_pair(self.a, np.full_like(self.r, 99))
        train = np.arange(len(self.a)) > 0
        h = c._history_pair(self.a, self.r)
        before, slope = c._project(h, trace, train, 0.)
        changed = h.copy()
        changed[:, 1] += 8.
        changed[0, 0] -= 10.
        after, other = c._project(changed, trace, train, 0.)
        np.testing.assert_array_equal(slope, other)
        np.testing.assert_array_equal(before[train, 0], after[train, 0])
        constant, _ = c._project(.15*trace, trace, train, 0.)
        np.testing.assert_array_equal(constant, 0.)
        trace[train, 0] = 0.
        _, fallback = c._project(h, trace, train, .2)
        np.testing.assert_array_equal(fallback, .2)

    def test_preserving_personal_columns_after_refitting(self):
        from dmpm import transfer

        a, r = self.a[:, 0], self.r[:, 0]
        ids = transfer._folds(len(a), 44)
        x = c._block_matrix(a, r, 40)
        cols = c._indices("trial_norm")
        pick = c._personal_clock(x, (a == 2).astype(float), ids, cols, True)
        keep = (pick[2] + 2) % len(cols)
        frozen = c._fixed_grid(x, cols, ids, pick, keep)
        np.testing.assert_array_equal(frozen[2], keep)
        for i in range(len(a)):
            rms = c._divisors(np.take(x[ids != ids[i]], cols, axis=-1))
            self.assertAlmostEqual(frozen[1][i, -1]*rms[keep[i]],
                                   pick[1][i, -1]*rms[pick[2][i]])
            np.testing.assert_array_equal(frozen[1][i, :2], pick[1][i, :2])

    def test_trace_predictions_obey_score_then_update(self):
        from dmpm import transfer

        ids = transfer._folds(len(self.a), 44)

        def run(a, r):
            m = c._history_pair(a, np.full_like(r, 99))
            return c._trace_models(a, r, ids, c._history_pair(a, r), m)
        original, choice, shared = run(self.a, self.r)
        self.assertEqual(len(original), 13)
        a, r = self.a.copy(), self.r.copy()
        a[:, 1, 32:] = 3-a[:, 1, 32:]
        r[:, 1, 32:] = 100-r[:, 1, 32:]
        revised, picked, group = run(a, r)
        self.assertEqual(shared, group)
        for key in choice:
            np.testing.assert_array_equal(choice[key], picked[key])
            np.testing.assert_array_equal(original[key][:, :33], revised[key][:, :33])

    def test_profile_refits_each_column_and_scores_its_own_solution(self):
        from dmpm import transfer

        rng = np.random.default_rng(948)
        common = rng.normal(size=(2, 30, 5))
        signal = rng.normal(size=(2, 30, 3))
        weights = rng.normal(size=(3, 6))
        y = rng.integers(0, 2, 30)
        pred, idx = c._profile(common, signal, y, weights)
        costs = []
        for k, w in enumerate(weights):
            all_x = np.concatenate((common, signal[:, :, k:k+1]), axis=2)
            offset = all_x[0] @ w
            theta = transfer._local(offset, y, common[0, :, 0])[0]
            z = all_x @ w + theta[0] + theta[1]*common[:, :, 0]
            costs.append(np.logaddexp(0., (1.-2*y)*z[0]).sum()+.5*theta@theta)
            np.testing.assert_allclose(pred[:, k], z[1], atol=1.e-13)
        self.assertEqual(idx, np.argmin(costs))
        common[1] *= -10.
        signal[1] += 100.
        self.assertEqual(idx, c._profile(common, signal, y, weights)[1])

    def test_choice_diagnostics_match_original_paths(self):
        from dmpm import transfer

        q = c.transfer_check(self.a, self.r, seed=transfer.SEED, traces=True)
        obs = q["choice_traces"]
        json.dumps(obs, allow_nan=False)
        self.assertLess(obs["identity_max_error"], 1.e-14)
        for ref, stages in obs["paths"].items():
            for key in ("frozen", "refit", "reselected"):
                row = stages[key]
                self.assertAlmostEqual(row["gap"], row["first"]+row["stay"]+row["switch"])
            expected = q["rms_"+ref]["paired"]["trial_norm_minus_arm_raw"]["log_loss"]
            self.assertAlmostEqual(stages["reselected"]["gap"], expected["mean"])
            for name, info in obs["centers"][ref].items():
                if "residual" in name:
                    self.assertEqual(info["personal_changes"], 0)
                    self.assertLess(info["logit_max_change"], 1.e-8)
        for mode in ("", "profile_", "shared_"):
            for kind in ("raw", "residual"):
                model = mode+kind
                pair = obs["paired"][model+"_gap"]
                expected = (obs["models"][model+"_trial_norm"]["log_loss"]
                            - obs["models"][model+"_arm_raw"]["log_loss"])
                self.assertAlmostEqual(pair["log_loss"]["mean"], expected)
                self.assertLessEqual(pair["drop_one_range"][0], expected+1.e-12)
                self.assertGreaterEqual(pair["drop_one_range"][1], expected-1.e-12)
                self.assertAlmostEqual(sum(pair["first_stay_switch"].values()), expected)
