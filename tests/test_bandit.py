import io
import json
from random import Random
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import bandit as b


@unittest.skipIf(np is None, "optional NumPy dependency")
class BanditTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9847)
        self.a = rng.integers(1, 3, (5, 2, 72))
        self.r = rng.integers(1, 100, self.a.shape)

    def test_prior_only_and_reset(self):
        a = np.array([[2, 1, 2, 2, 1, 1]])
        r = np.array([[99, 99, 1, 50, 27, 6]])
        rows = np.stack(list(b._features(a, r)))[:, 0]
        np.testing.assert_array_equal(rows[0], 0.)
        np.testing.assert_array_equal(rows[1:, :2], [[1, 1], [-1, -1], [1, -1], [1, 0],
                                                    [-1, 23 / 49]])
        for i, (name, h) in enumerate(b._TIME, 2):
            def weight(t):
                if name == "equal":
                    return 1.
                if name == "hyperbolic":
                    return h / (h + t)
                if name == "single":
                    return 2 ** (-t / h)
                return (2 ** (-4 * t / h) + 2 ** (-8 * t / (45 * h))) / 2

            wanted = (weight(3) - weight(2) - weight(1)) / (1 + sum(map(weight, (1, 2, 3))))
            self.assertAlmostEqual(rows[3, i], wanted)
        # At t=3 Q1=alpha, Q2=(1-alpha)*alpha-alpha after just two updates to Q2.
        for alpha in b.ALPHAS:
            j = b._COLS["q", alpha][-1]
            self.assertAlmostEqual(rows[3, j], -alpha ** 2 - alpha)
        a[:, 3:] = 3 - a[:, 3:]
        r[:, 3:] = 1
        changed = np.stack(list(b._features(a, r)))[:, 0]
        np.testing.assert_array_equal(changed[:4], rows[:4])
        self.assertFalse(np.array_equal(changed[4], rows[4]))

    def test_schur_solution_and_personal_reselection(self):
        a, r = self.a[:, 0], self.r[:, 0]
        fits, personal, worst = b._fit(a, r)
        self.assertLessEqual(worst, 1e-8)
        n, trials = a.shape
        x = np.stack(list(b._features(a, r)), axis=1)
        y = (a == 2).reshape(-1).astype(float)
        intercepts = np.repeat(np.eye(n), trials, axis=0)
        winners, costs = {}, {}
        individual = {k: [] for k in ("single", "dual", "q")}
        for (name, scale), cols in b._COLS.items():
            features = np.take(x, cols, axis=2).reshape(n * trials, len(cols))
            design = np.column_stack((intercepts, features))
            w = np.zeros(design.shape[1])
            for _ in range(15):
                p = 1 / (1 + np.exp(-design @ w))
                g = design.T @ (p - y) + w
                if np.max(abs(g)) < 1e-11:
                    break
                h = design.T @ ((p * (1 - p))[:, None] * design) + np.eye(len(w))
                w -= np.linalg.solve(h, g)
            self.assertLess(np.max(abs(g)), 1e-10)
            loss = np.logaddexp(0, (1 - 2 * y) * (design @ w)).sum() + w @ w / 2
            if name not in costs or loss < costs[name]:
                winners[name], costs[name] = (scale, w), loss
            if name in individual:
                fit = fits[name]
                z = design @ np.r_[fit.intercepts, fit.slopes]
                losses = np.logaddexp(0, (1 - 2 * y) * z).reshape(n, trials)
                individual[name].append(losses.mean(axis=1))
        for name, (scale, w) in winners.items():
            fit = fits[name]
            self.assertEqual(scale, fit.scale)
            np.testing.assert_allclose(np.r_[fit.intercepts, fit.slopes], w, atol=1e-8)
        for name, losses in individual.items():
            grid = b.ALPHAS if name == "q" else b.GRID
            cols = np.array([b._COLS[name, v][-1] for v in grid])
            np.testing.assert_array_equal(personal[name], cols[np.argmin(losses, axis=0)])

    def test_locked_scores_and_paired_aggregation(self):
        a, r = self.a, self.r
        fits, personal, worst = b._fit(a[:, 0], r[:, 0])
        for fit in fits.values():
            self.assertFalse(fit.intercepts.flags.writeable or fit.slopes.flags.writeable)
        self.assertFalse(any(v.flags.writeable for v in personal.values()))
        with patch.object(b, "_fit", return_value=(fits, personal, worst)) as lock:
            report = b.study(a, r)
            lock.assert_called_once()
            for got, data in zip(lock.call_args.args, (a, r)):
                np.testing.assert_array_equal(got, data[:, 0])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        for row in report["models"].values():
            self.assertLessEqual(set(row), {"log_loss", "brier", "h", "alpha"})
        changed = r.copy()
        changed[:, :, -1] = 100 - r[:, :, -1]  # No next trial and no carry into block two.
        self.assertEqual(report, b.study(a, changed))
        # Recompute both losses by person from fixed block-one coefficients.
        x = np.stack(list(b._features(a[:, 1], r[:, 1])), axis=1)
        y = (a[:, 1] == 2).astype(float)
        scores = {}
        models = {**fits, **{f"personal_{k}": fits[k] for k in personal}}
        for key, fit in models.items():
            features = np.take(x, fit.cols, axis=2)
            if key.startswith("personal_"):
                for i, j in enumerate(personal[key[9:]]):
                    features[i, :, -1] = x[i, :, j]
            z = fit.intercepts[:, None] + features @ fit.slopes
            p = 1 / (1 + np.exp(-z))
            scores[key] = (-np.log(np.where(y, p, 1 - p)).mean(axis=1),
                           ((p - y) ** 2).mean(axis=1))
            for metric, values in zip(("log_loss", "brier"), scores[key]):
                self.assertAlmostEqual(report["models"][key][metric], values.mean())
        pairs = {(k, "dual"): v for k, v in report["paired"].items()}
        pairs["single", "personal_single"] = report["personal_gain"]
        for key, pair in report["posthoc"]["paired"].items():
            pairs[tuple(key.split("_minus_"))] = pair
        self.assertEqual(len(pairs), 16)
        for (left, right), pair in pairs.items():
            for i, metric in enumerate(("log_loss", "brier")):
                d = scores[left][i] - scores[right][i]
                se = d.std(ddof=1) / np.sqrt(len(d))
                self.assertAlmostEqual(pair[metric]["mean"], d.mean())
                self.assertAlmostEqual(pair[metric]["se"], se)
                self.assertEqual(pair[metric]["positive"], int((d > 0).sum()))
                if left == "single" and right == "personal_single":
                    self.assertEqual(pair[metric]["ties"], int((d == 0).sum()))
                np.testing.assert_allclose(pair[metric]["ci95"], d.mean() + np.array([-1, 1])
                                           * 1.96 * se, atol=1e-13)
        same = personal["single"] == fits["single"].cols[-1]
        self.assertEqual(report["diagnostics"]["same_single_h"], int(same.sum()))
        self.assertIs(report["diagnostics"]["same_single_h_exact"], True if same.any() else None)
        self.assertTrue(all(sum(v) == len(a) for v in report["posthoc"]["counts"].values()))

    def test_all_other_single_scales_with_duplicates(self):
        a, r = self.a, self.r
        fits, personal, _ = b._fit(a[:, 0], r[:, 0])
        fit = fits["single"]
        x = np.stack(list(b._features(a[:, 1], r[:, 1])), axis=1)
        signs = np.where(a[:, 1] == 2, -1, 1)
        duplicated = b._PERSONAL["single"][[2, 2, 3, 3, 3]]
        for chosen in (personal["single"], duplicated, np.full(len(a), duplicated[0])):
            losses = []
            for i, row in enumerate(x):
                def loss(j):
                    z = fit.intercepts[i] + row[:, (0, 1, j)] @ fit.slopes
                    return np.logaddexp(0, signs[i] * z).mean()

                own = loss(chosen[i])
                losses.extend(loss(j) - own for p, j in enumerate(chosen) if i != p)
            _, actual = b._score(a[:, 1], r[:, 1], fits, dict(personal, single=chosen))
            self.assertAlmostEqual(actual, np.mean(losses), places=14)
            if chosen is personal["single"]:
                self.assertEqual(actual, b.study(a, r)["posthoc"]["single_mismatch_penalty"])

    def test_ties_and_input_checks(self):
        a = self.a[:1]
        r = np.full_like(a, 50)
        report = b.study(a, r)
        self.assertEqual(report["models"]["q"]["alpha"], .05)
        for name in ("single", "dual", "hyperbolic"):
            self.assertEqual(report["models"][name]["h"], .5)
        self.assertIsNone(report["personal_gain"]["log_loss"]["se"])
        self.assertEqual(report["personal_gain"]["log_loss"]["mean"], 0.)
        self.assertIsNone(report["posthoc"]["single_mismatch_penalty"])
        for counts in report["posthoc"]["counts"].values():
            self.assertEqual(counts, [1, 0, 0, 0, 0, 0])
        for actions, rewards in ((a[:0], r[:0]), (a, r[:, 0]), (a * 0, r), (a, r * 2),
                                 (a, r * np.nan), (a[:, :, :-1], r[:, :, :-1])):
            with self.assertRaises(ValueError):
                b.study(actions, rewards)

    def test_observed_outcomes_only_and_block_order(self):
        a, r = self.a[0].ravel(), self.r[0].ravel()
        row = dict(actions=a, blocks=np.repeat([1, 2], 72),
                   reward_1=np.where(a == 1, r, np.nan),
                   reward_2=np.where(a == 2, r, np.nan))
        actions, rewards = b._observed(row)
        np.testing.assert_array_equal(actions, self.a[0])
        np.testing.assert_array_equal(rewards, self.r[0])
        # Changing an unavailable payoff must not affect the observed series.
        row["reward_1"][a == 2] = 99
        row["reward_2"][a == 1] = 1
        np.testing.assert_array_equal(b._observed(row)[1], rewards)
        for updates in (dict(blocks=row["blocks"][::-1]), dict(actions=a * 0),
                        dict(reward_1=np.full_like(r, 120)), dict(reward_2=r[:71])):
            with self.assertRaises(ValueError):
                b._observed({**row, **updates})

    def test_unknown_archive_and_invalid_draw_count(self):
        with self.assertRaisesRegex(ValueError, "Zenodo"):
            b.load_public(io.BytesIO(b"not the published archive"))
        for draws in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                b.public_study(io.BytesIO(b""), draws)

    def test_refit_resamples_people_and_repeats_penalty_per_copy(self):
        a, r = self.a, self.r
        b1 = b._refit_intervals(a, r, 3)
        self.assertEqual(b1, b._refit_intervals(a, r, 3))
        self.assertEqual(json.loads(json.dumps(b1, allow_nan=False)), b1)
        for counts in b1["grid_counts"].values():
            self.assertEqual(sum(counts.values()), 3)
        rng = Random(b1["seed"])
        fits, personal, _ = b._fit(a[:, 0], r[:, 0])
        scores, _ = b._score(a[:, 1], r[:, 1], fits, personal)
        static = scores["single"][:, 0] - scores["dual"][:, 0]
        fixed, refit = [], []
        for _ in range(3):
            ids = [rng.randrange(len(a)) for _ in a]
            fixed.append(static[ids].mean())
            # This call refits both the individual intercepts and the shared slopes.
            refit.append(b.study(a[ids], r[ids])["paired"]["single"]["log_loss"]["mean"])
        pair = b1["percentile_ci95"]["single_minus_dual"]["log_loss"]
        for key, x in (("fixed", fixed), ("refit", refit)):
            np.testing.assert_allclose(pair[key], np.percentile(x, [2.5, 97.5]), atol=1e-14)
        self.assertEqual(pair["opposite_sign"], sum(x * y < 0 for x, y in zip(fixed, refit)))

    def test_block_label_equivariance(self):
        a, r = self.a, self.r
        fits, personal, _ = b._fit(a[:, 0], r[:, 0])
        scores, penalty = b._score(a[:, 1], r[:, 1], fits, personal)
        flipped = {k: v._replace(intercepts=-v.intercepts) for k, v in fits.items()}
        mapped, diff = b._score(3 - a[:, 1], r[:, 1], flipped, personal)
        for k in scores:
            np.testing.assert_allclose(scores[k], mapped[k], atol=1e-14)
        self.assertAlmostEqual(penalty, diff)

    def test_matched_switch_donors_exclude_self_and_singletons(self):
        train = np.array([[1, 1, 1], [2, 2, 2], [1, 2, 2], [1, 1, 2], [1, 2, 1]])
        index = np.array([0, 0, 1, 2, 5])
        chosen = b._PERSONAL["single"][index]
        losses = np.random.default_rng(872).random((5, 6))
        data = b._matched(losses, chosen, train)
        self.assertEqual((data["eligible"], data["total"], data["strata"]), (4, 5, 2))
        self.assertEqual(data["different_scale_rate"], .5)
        own = losses[np.arange(4), index[:4]]
        paired = losses[np.arange(4), index[[1, 0, 3, 2]]]
        all_donors = [losses[i, index[j]] - own[i] for i in range(4)
                      for j in range(5) if i != j]
        self.assertAlmostEqual(data["matched"], np.mean(paired - own))
        self.assertAlmostEqual(data["unrestricted"], np.mean(all_donors))
        for k in ("matched", "unrestricted", "different_scale_rate"):
            self.assertIsNone(b._matched(losses[:1], chosen[:1], train[:1])[k])

    def test_q_choice_clock_with_identical_signed_reward_history(self):
        a = np.array([[1] * 23 + [2] * 48 + [1], [2] * 23 + [1] * 23 + [2] * 25 + [1]])
        r = np.array([[1] * 46 + [50] * 26, [99] * 46 + [50] * 26])
        final = list(b._features(a, r))[-1]
        j = b._COLS["q", .4][-1]
        np.testing.assert_array_equal(final[0, :2 + len(b._TIME)], final[1, :2 + len(b._TIME)])
        self.assertAlmostEqual(abs(final[0, j] - final[1, j]), 1.99997852, places=7)

    def test_within_stratum_reference_distribution(self):
        # Six assignments with labels A,A,B have three equally likely scores.
        import itertools

        cols = b._PERSONAL["single"]
        chosen = cols[[0, 0, 1]]
        losses = np.zeros((3, len(cols)))
        losses[:, :2] = [[1., 3.], [1., 2.], [4., 1.]]
        data = b._matched(losses, chosen, np.ones((3, 72)))
        result = data["allocation"]
        self.assertAlmostEqual(data["matched"], 1.5)
        self.assertAlmostEqual(data["different_scale_rate"], 2 / 3)
        self.assertAlmostEqual(result["self_rate"], 1 / 3)
        self.assertAlmostEqual(result["change_rate"], 4 / 9)
        null = []
        for order in itertools.permutations([0, 0, 1]):
            score = sum((sum(losses[i, list(order)]) - 3 * losses[i, j]) / 6
                        for i, j in enumerate(order))
            null.append(score)
        self.assertAlmostEqual(np.mean(null), 0.)
        self.assertAlmostEqual(result["sd"] ** 2, np.var(null))
        self.assertAlmostEqual(result["upper"], 1 / 3, delta=.025)
        losses[:, :2] = [[1., 3.], [2., 4.], [3., 5.]]
        ref = b._matched(losses, chosen, np.ones((3, 72)))["allocation"]
        self.assertEqual((ref["variable_strata"], ref["sd"], ref["upper"]), (0, 0., 1.))
        self.assertIsNone(b._matched(losses[:1], chosen[:1], np.ones((1, 72)))["allocation"])

    def test_refit_reward_precision_and_candidate_family(self):
        # A two-person case in which half-precision scaling changes Q's winning rate.
        actions = np.tile([[1, 2, 1, 1, 2, 2] * 12, [1, 2] * 36], (2, 1, 1))
        rewards = np.tile([[13, 9, 9] * 24, [1, 99] * 36], (2, 1, 1))
        reference = b._refit_intervals(actions, rewards.astype(float), 2)
        self.assertEqual(reference["grid_counts"]["q"], {"0.1": 2})
        qdiff = reference["percentile_ci95"]["q_minus_dual"]["log_loss"]
        self.assertAlmostEqual(qdiff["refit"][0], -.086621469, places=7)
        for dtype in (np.float16, np.float32, np.uint8):
            self.assertEqual(b._refit_intervals(actions, rewards.astype(dtype), 2), reference)
        x = np.stack(list(b._features(self.a[:, 0], self.r[:, 0])), axis=1)
        y = (self.a[:, 0] == 2).astype(np.uint8)
        fits, personal, _ = b._fit(self.a[:, 0], self.r[:, 0])
        fit = fits["single"]
        np.testing.assert_array_equal(b._reselect(fit, b._PERSONAL["single"], x, y),
                                      personal["single"])
        for invalid in ([-1], [3, -1], [0], [5.], [3, 10], [27], []):
            with self.assertRaises(ValueError):
                b._reselect(fit, invalid, x, y)

    def test_check_options_are_explicit(self):
        with self.assertRaises(ValueError):
            b.public_study(io.BytesIO(), checks=1)
        with patch.object(b, "load_public", return_value=(self.a, self.r)) as load, \
                patch.object(b, "_checks", return_value={"done": True}) as checks:
            self.assertNotIn("checks", b.public_study(io.BytesIO()))
            checks.assert_not_called()
            self.assertEqual(b.public_study(io.BytesIO(), checks=True)["checks"], {"done": True})
            self.assertEqual(load.call_count, 2)
            checks.assert_called_once_with(self.a, self.r)
