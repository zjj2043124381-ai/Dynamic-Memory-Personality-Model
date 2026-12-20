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

    def test_mirrored_stimuli_match_nuisance_controls(self):
        from collections import Counter
        grid = np.asarray(older.WIDE)
        for row in older._MIRRORS.values():
            a, r = row
            for arm in "12":
                trace = [v for v, k in zip(r, a) if k == arm]
                self.assertEqual(trace[-2:], ["0", "0"])
                self.assertEqual(Counter(trace)["+"], Counter(trace)["-"])
            f = older._probe_features(a, r, 49, grid)
            np.testing.assert_array_equal(f[0, :8], f[1, :8])
            np.testing.assert_array_equal(f[0, 38:], f[1, 38:])
            np.testing.assert_allclose(f[0, 8:38], -f[1, 8:38])
            half = older._probe_features(a, r, 30, grid)
            np.testing.assert_allclose(half[:, 8:38], f[:, 8:38]*30/49)
            v, t = older._polynomials(a, r)
            for j, rate in enumerate(grid):
                self.assertAlmostEqual(f[0, 8+j], sum(c*(1-rate)**i for i, c in enumerate(v)))
                self.assertAlmostEqual(f[0, 23+j], -sum(c*(1-rate)**i for i, c in enumerate(t)))

    def test_mirror_sign_can_fail_outside_the_design_range(self):
        from fractions import Fraction
        row = older._MIRRORS["short_range"]
        narrow = older._probe_features(*row, 49, [.05, .2])
        self.assertGreater(narrow[0, 10], 0)
        self.assertLess(narrow[0, 11], 0)
        with self.assertRaises(ArithmeticError):
            older._proof(older._polynomials(*row))
        row = older._MIRRORS["wide_range"]
        proof = older._proof(older._polynomials(*row))
        self.assertEqual(Fraction(proof["minimum"]), Fraction(6551599, 1280000000))
        grid = np.linspace(.01, .95, 471)
        f = older._probe_features(*row, 49, grid)
        self.assertTrue((f[0, 8:479] > 0).all())
        self.assertTrue((f[0, 479:950] < 0).all())
        self.assertAlmostEqual(f[0, 478], float(Fraction(proof["minimum"])))
        for a, r in (("1212", "000+"), ("1111", "0000"), ("1212", "00")):
            with self.assertRaises(ValueError):
                older._probe_features(a, r, 30, grid)

    def test_integer_bound_for_mirrored_histories(self):
        from fractions import Fraction
        with self.assertRaises(ValueError):
            older._endpoint_search(Fraction(1, 380))
        cert = older._endpoint_search(Fraction(6551599, 1280000000))
        self.assertEqual(cert, dict(stream_pairs=2014, kept=16, schedules=462, endpoint_ties=1))
        with self.assertRaises(ArithmeticError):
            older._endpoint_search(Fraction(1, 200))

    def test_shortest_balanced_probe_and_exact_bounds(self):
        from fractions import Fraction as F
        cases = [(10, F(63992019, 25600000000), 3780, 2),
                 (14, F(16359, 3200000), 660, 1),
                 (16, F(8189, 1600000), 29601, 9)]
        for length, target, count, ties in cases:
            row = older._MIRRORS["balanced_" + str(length)]
            self.assertEqual(row[0].count("2"), length//2)
            proof = older._proof(older._polynomials(*row), length)
            self.assertEqual(F(proof["minimum"]), target)
            self.assertEqual(proof["upper_search"]["schedules"], count)
            self.assertEqual(proof["upper_search"]["endpoint_ties"], ties)
        self.assertEqual(older._endpoint_search(0, 8)["schedules"], 420)
        with self.assertRaises(ValueError):
            older._endpoint_search(F(1, 20), 32)

    def test_fixed_schedule_aliases_trial_age_with_one_reward(self):
        from itertools import product

        actions = older._MIRRORS["wide_range"][0]
        self.assertEqual(actions, "12222222222111")
        # L is the visit tail, G the trial tail and p the reward at step 12.
        # Test G - x^3 L = -p x (1 - x^3 + x^4 - x^11) coefficient by coefficient.
        counts = {-1: 0, 0: 0, 1: 0}
        for free in product("-0+", repeat=10):
            if free.count("+") != 4 or free.count("-") != 4:
                continue
            p = "-0+".index(free[-1]) - 1
            if "-0+".index(free[0]) - 1 != -p:
                continue
            rewards = "".join(free[:9]) + "00" + free[-1] + "00"
            visit, minus_trial = older._polynomials(actions, rewards)
            target = {1: p, 4: -p, 5: p, 12: -p}
            coefficients = [0]*14
            for i, value in enumerate(minus_trial):
                coefficients[i] += value
            for i, value in enumerate(visit):
                coefficients[i+3] += value
            self.assertEqual(coefficients, [target.get(i, 0) for i in range(14)])
            counts[p] += 1
        self.assertEqual(counts, {-1: 560, 0: 70, 1: 560})

    def test_swapping_equal_rewards_breaks_the_fixed_position_alias(self):
        # Identical raw sequence and within-arm sequences, different assignment
        # of the two losses at 8 and 9. Both arms are visited seven times.
        rewards = "0+-++0---00+00"
        first, second = "11122221222111", "11122222122111"
        for schedule in (first, second):
            streams = ["".join(r for a, r in zip(schedule, rewards) if a == arm)
                       for arm in "12"]
            self.assertEqual(streams, ["0+--+00", "++0--00"])
        rates = np.asarray(older.WIDE)
        x = 1 - rates
        n = len(rates)
        a, b = [older._probe_features(s, rewards, 49, rates) for s in (first, second)]
        np.testing.assert_array_equal(a[:, :8], b[:, :8])
        np.testing.assert_allclose(a[:, 8:8+n], b[:, 8:8+n], atol=1e-14)
        delta = a[:, 8+n:8+2*n] - b[:, 8+n:8+2*n]
        expected = -2*x**4*(1-x)
        np.testing.assert_allclose(delta, [expected, -expected], atol=1e-14)
        self.assertTrue(np.all(delta[0] < 0))

    def test_probe_is_frozen_before_block_two(self):
        scores = older.study(self.a, self.r, seed=9, grid=self.grid)["mirrors"]
        self.a[:, 1] = 3-self.a[:, 1]
        self.r[:, 1] = 100-self.r[:, 1]
        changed = older.study(self.a, self.r, seed=9, grid=self.grid)["mirrors"]
        self.assertEqual(scores, changed)
        for row in scores.values():
            for key in ("count", "personal_count", "recent"):
                self.assertEqual(row["49"][key]["mean"], 0.)
            n = row["49"]["personal_opposite"]
            self.assertLessEqual(n["expected"]+n["reversed"], len(self.a))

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
