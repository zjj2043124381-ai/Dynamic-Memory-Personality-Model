import json
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import bandit, older, transfer


@unittest.skipIf(np is None, "optional NumPy dependency")
class OlderRewardTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(99267)
        self.a = rng.integers(1, 3, (10, 2, 72))
        self.r = rng.integers(1, 100, self.a.shape)
        self.grid = (.2, .6, .95)

    def test_direct_history_and_q_decomposition(self):
        a, r = self.a[:2, 0], self.r[:2, 0]
        x = older._matrix(a, r, bandit.ALPHAS)
        size = len(bandit.ALPHAS)
        np.testing.assert_array_equal(x[:, 0], 0)
        for t, features in enumerate(bandit._features(a, r)):
            for i in (0, 1):
                last, seen, recency = 0., 0, 0.
                tails = np.zeros((3, size))
                for arm, sign in ((1, -1), (2, 1)):
                    visits = list(np.flatnonzero(a[i, :t] == arm))[::-1]
                    if visits:
                        last += sign * (r[i, visits[0]] - 50) / 49
                        seen += sign
                        recency += sign / (t - visits[0])
                    for age, j in enumerate(visits[1:], start=2):
                        for k, alpha in enumerate(bandit.ALPHAS):
                            reward = sign * (r[i, j] - 50) / 49
                            tails[0, k] += reward * (1-alpha)**(age-2)
                            tails[1, k] += reward * (1-alpha)**(t-j-2)
                            tails[2, k] += sign * (1-alpha)**(age-2)
                np.testing.assert_allclose(x[i, t, 5:8], [last, seen, recency], atol=1e-14)
                np.testing.assert_allclose(x[i, t, 8:], tails.ravel(), atol=1e-14)
                alphas = np.asarray(bandit.ALPHAS)
                q = alphas * (last + (1-alphas)*tails[0])
                np.testing.assert_allclose(q, features[i, -size:], atol=1e-14)

    def test_temporal_order_symmetry_and_current_reward(self):
        a, r = self.a[:, 0], self.r[:, 0]
        x = older._matrix(a, r, self.grid)
        y = older._matrix(3-a, r, self.grid)
        np.testing.assert_allclose(x, -y, atol=1e-14)
        changed = r.copy()
        changed[:, 27] = 1 + (r[:, 27] % 99)
        z = older._matrix(a, changed, self.grid)
        np.testing.assert_array_equal(x[:, :28], z[:, :28])
        np.testing.assert_array_equal(x[:, 28, 8:], z[:, 28, 8:])
        np.testing.assert_array_equal(x[:, :, -3:], z[:, :, -3:])
        self.assertTrue(np.any(x[:, 28, 5] != z[:, 28, 5]))

    def test_outer_people_isolated_and_scores_replay(self):
        a, r = self.a, self.r
        seed = 581
        ids = transfer._folds(len(a), seed)
        y = (a[:, 0] == 2).astype(float)
        x = older._matrix(a[:, 0], r[:, 0], self.grid)
        locks = older._freeze(x, y, ids, len(self.grid))
        i, j = np.flatnonzero(ids == 0)
        x[j] *= -.3
        y[j] = 1 - y[j]
        modified = older._freeze(x, y, ids, len(self.grid))
        future = older._matrix(a[:, 1], r[:, 1], self.grid)
        report = older.study(a, r, grid=self.grid, seed=seed)
        json.dumps(report, allow_nan=False)
        for name, lock in locks.items():
            np.testing.assert_array_equal(lock.weights[i], modified[name].weights[i])
            self.assertEqual(lock.column[i], modified[name].column[i])
            self.assertEqual(lock.intercept[i], modified[name].intercept[i])
            z = older._apply(future, lock)
            np.testing.assert_allclose(z[:, 0], lock.intercept, atol=1e-14)
            p = 1 / (1 + np.exp(-z))
            prob = np.where(a[:, 1] == 2, p, 1-p)
            row = report["models"][name]
            self.assertAlmostEqual(row["log_loss"], float(-np.log(prob).mean()))
            self.assertAlmostEqual(row["brier"], float(((1-prob)**2).mean()))
            if name.startswith("personal_"):
                self.assertEqual(sum(row["counts"]), len(a))
            elif name != "recent":
                self.assertEqual(len(row["outer_alpha"]), 5)
        for name, row in report["paired"].items():
            left, right = name.split("_minus_")
            diff = report["models"][left]["log_loss"] - report["models"][right]["log_loss"]
            self.assertAlmostEqual(row["log_loss"]["mean"], diff)
            self.assertAlmostEqual(np.mean(row["fold_means"]), diff)
        changed = self.a.copy()
        changed[:, 1] = 3 - changed[:, 1]
        other = older.study(changed, r, grid=self.grid, seed=seed)
        for name, row in report["models"].items():
            for key in ("outer_alpha", "counts"):
                self.assertEqual(row.get(key), other["models"][name].get(key))

    def test_zero_payoff_signals_and_invalid_rates(self):
        r = np.full_like(self.a, 50)
        report = older.study(self.a, r, seed=9, grid=self.grid)
        for family in ("arm", "trial"):
            row = report["models"]["personal_" + family]
            self.assertEqual(row["counts"], [10, 0, 0])
            self.assertAlmostEqual(row["log_loss"], report["models"]["recent"]["log_loss"])
        for grid in ((), (0,), (1,), (.3, .2), (.1, .1), (float("nan"),)):
            with self.assertRaises(ValueError):
                older.study(self.a, r, seed=9, grid=grid)
