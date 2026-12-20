"""Positive and negative controls for two-stage response adaptation."""

import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import response as d


def example():
    rng = np.random.default_rng(183)
    a = rng.integers(1, 3, (10, 2, 72))
    r = rng.integers(1, 100, size=a.shape)
    return a, r


@unittest.skipIf(np is None, "optional NumPy dependency")
class ResponseTests(unittest.TestCase):
    def test_nested_splits_keep_people_separate(self):
        a, r = example()
        ids = d.tr._folds(len(a), 29)
        x = d._features(a[:, 0], r[:, 0])
        z = d._features(a[:, 1], r[:, 1])
        y = a[:, 0] == 2
        with patch.object(d, "_fit", wraps=d._fit) as fit:
            d._fit_people(x, y, z, ids)
        self.assertEqual(fit.call_count, 15)
        for call, omit in zip(fit.call_args_list[:10], d.combinations(range(5), 2)):
            keep = ~np.isin(ids, omit)
            np.testing.assert_array_equal(call.args[0], x[keep, :48])
            np.testing.assert_array_equal(call.args[1], y[keep, :48])
        for fold, call in enumerate(fit.call_args_list[10:]):
            np.testing.assert_array_equal(call.args[0], x[ids != fold])

    def test_other_member_of_held_fold_is_invisible(self):
        a, r = example()
        ids = d.tr._folds(len(a), 29)
        i, j = np.flatnonzero(ids == 0)
        z = d._features(a[:, 1], r[:, 1])

        def run():
            x = d._features(a[:, 0], r[:, 0])
            paths, fixed, chosen, shared, indices = d._fit_people(x, a[:, 0] == 2, z, ids)
            return paths[i], fixed[i], chosen[0], shared[0], indices[i]

        before = run()
        a[j, 0] = 3-a[j, 0]
        r[j, 0] = 100-r[j, 0]
        for left, right in zip(before, run()):
            np.testing.assert_allclose(left, right, atol=1e-10)

    def test_future_updates_strictly_after_current_score(self):
        a, r = example()
        x = d._features(a[:, 0], r[:, 0])
        fit = d._fit(x[:-1], (a[:-1, 0] == 2))
        y = a[-1:, 0] == 2

        def run():
            return d._predict(fit, x[-1:], y, d._features(a[-1:, 1], r[-1:, 1]))

        before = run()
        a[-1, 1, 43:] = 3-a[-1, 1, 43:]
        r[-1, 1, 43:] = 100-r[-1, 1, 43:]
        after = run()
        for i in (0, 1):
            np.testing.assert_allclose(before[i][..., :44], after[i][..., :44])
            self.assertGreater(np.max(np.abs(before[i][..., 44:] - after[i][..., 44:])), .001)
        np.testing.assert_array_equal(before[2], after[2])

    def test_zero_spread_matches_separate_intercept_and_inertia_fit(self):
        rng = np.random.default_rng(714)
        offset = rng.normal(size=30)
        previous = rng.choice([-1., 1.], size=30)
        y = rng.integers(0, 2, size=30)
        theta, cost = d._personal(offset, y, previous, np.zeros(30))
        direct, _ = d.tr._local(offset, y, previous)
        np.testing.assert_allclose(theta, [*direct, 0.], atol=1e-8)
        z = offset + direct[0] + previous*direct[1]
        self.assertAlmostEqual(cost, np.logaddexp(0., (1-2*y)*z).sum() + direct @ direct/2)

    def test_each_local_gradient_is_zero(self):
        rng = np.random.default_rng(34)
        shape = (6, 5, 24)
        signal = rng.normal(size=shape)
        signal[:, 0] = 0.
        prev = rng.choice([-1., 1.], size=(1, 1, 24))
        prog = rng.normal(size=(6, 1, 24))
        y = rng.integers(0, 2, size=(1, 1, 24))
        theta, _ = d._personal(prog, y, prev, signal)
        for i, j in np.ndindex(6, 5):
            design = np.stack((np.ones(24), prev.ravel(), signal[i, j]), axis=1)
            z = prog[i, 0] + design @ theta[i, j]
            err = y.ravel() - 1/(1+np.exp(-z))
            np.testing.assert_allclose(design.T @ err, theta[i, j], atol=1e-8)

    def test_fold_stratified_resampling_preserves_identity(self):
        ids = d.tr._folds(230, d.tr.SEED)
        sample = d._resample(ids, np.random.default_rng(80))
        self.assertLess(len(set(sample)), len(sample))
        np.testing.assert_array_equal(ids[sample], ids)
        np.testing.assert_array_equal(sample, d._resample(ids, np.random.default_rng(80)))

    def test_switch_strata_conserve_loss(self):
        g = d._groups(np.array([0, 12, 13, 23, 24]), np.array([.1, -.1, .2, .1, -.2]))
        self.assertEqual([g[k]["n"] for k in g], [2, 2, 1])
        self.assertAlmostEqual(sum(row["contribution"] for row in g.values()), .02)
        self.assertIsNone(d._groups(np.array([0]), np.array([1.]))["high"]["gap"])

    def test_no_reward_information_no_separation(self):
        a = np.ones((5, 2, 72), dtype=int)
        a[::2] = 2
        out = d.study(a, np.full_like(a, 50), draws=2)
        self.assertEqual(out["scores"]["tuned"]["ties"], 5)
        self.assertEqual(out["scores"]["tuned_spreads"], [[0., 0.]]*5)
        self.assertIsNone(out["switches"]["correlation"])
        np.testing.assert_allclose(out["ci95"]["tuned"], [0., 0.])
        self.assertEqual(out["switches"]["zero"], [5, 5])

    def test_invalid_observations_and_draws(self):
        a, r = example()
        for x, y in [(a, r[:, :1]), (a[:, :, :70], r[:, :, :70]),
                     (a.astype(bool), r), (a, r.astype(bool)), (a, r.astype(complex)),
                     (a*0, r), (a, r*0), (a, np.full_like(r, np.nan, dtype=float))]:
            with self.assertRaises(ValueError):
                d.study(x, y)
        for bad in (-1, 1, True, 2.5):
            with self.assertRaises(ValueError):
                d.study(a, r, draws=bad)
