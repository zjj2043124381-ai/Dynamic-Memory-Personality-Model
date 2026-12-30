"""Exact history matching, path mixture and cost checks."""
import itertools
import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import ownership as o


@unittest.skipIf(np is None, "requires numpy and scipy")
class OwnershipTests(unittest.TestCase):
    def test_all_mismatches_equal_uniform_derangement(self):
        rng = np.random.default_rng(610)
        g = rng.normal(size=(5, 5))
        expected = o.attribution(g)
        perms = [idx for idx in itertools.permutations(range(5))
                 if all(i != j for i, j in enumerate(idx))]
        off = np.stack([g[np.arange(5), p] for p in perms])
        self.assertAlmostEqual(expected["other"]["mean"], off.mean())
        self.assertAlmostEqual(expected["effect"]["mean"], g.trace()/5-off.mean())
        self.assertAlmostEqual(expected["other"]["tail"], np.sort(off.mean(0))[:2].mean())

    def test_jackknife_deletes_both_roles(self):
        a = np.array([[0., 3., -2., 8.], [1., 5., -4., 1.],
                      [0., 0., 0., -1.], [2., -4., 3., 0.]])
        out = o.attribution(a)
        left = []
        for i in range(4):
            d = np.delete(np.delete(a, i, 0), i, 1)
            left.append(np.mean(np.diag(d))-np.mean(d[~np.eye(3, dtype=bool)]))
        self.assertAlmostEqual(out["leave_min"], min(left))
        self.assertAlmostEqual(out["leave_max"], max(left))
        self.assertAlmostEqual(out["jackknife_se"], np.sqrt(3)*np.std(left))
        tie = o.attribution(np.ones((4, 4)))
        self.assertEqual(tie["effect"]["better"] + tie["effect"]["worse"], 0)

    def test_sequential_mixture_not_future_lookup(self):
        p = np.array([.1, .4, .9, .3, .45, .8])
        q = np.array([.8, .6, .5, .8, .15, .9])
        for w in (.1, .5, .92):
            posterior = w
            net = 0.
            for t, (a, b) in enumerate(zip(p, q), 1):
                step = (1-posterior)*a+posterior*b
                posterior *= b/step
                net += np.log(step/a)
                ratio = np.log(q[:t]/p[:t]).sum()
                self.assertAlmostEqual(o.mix_gain(ratio, t, w), net/t)
                self.assertGreaterEqual(net, np.log1p(-w)-1.e-12)
        self.assertAlmostEqual(o.mix_gain(-1.e6, 150), -np.log(2.)/150)

    def test_overlay_identity_and_null(self):
        x = np.array([.4, .7, .95, .1])
        p = np.array([[.75, .73, .6, .02], [.3, .31, .25, .47]])
        np.testing.assert_allclose(o.overlay(x, p, x), p, rtol=0, atol=1.e-15)
        np.testing.assert_allclose(o.overlay(x, p[0], p[0]), x, rtol=0, atol=1.e-15)
        with self.assertRaises(ValueError):
            o.overlay(x, x*0, x)
        with self.assertRaises(ValueError):
            o.attribution(p)

    def test_true_diagonal_and_shifted_order(self):
        rng = np.random.default_rng(623)
        pairs = [(rng.choice([-1., 1.], (120, 3)), rng.choice([-1., 1.], (150, 3)))
                 for _ in range(3)]
        name = "state_window"
        n = o.g.v.l.designs(pairs[0][0], (name,))[name].shape[1]
        prior = rng.normal(size=n)*.1
        ref = o.common(pairs, prior)
        result = o.crossed(pairs, name, prior, 1., ref)
        all_prob, y, _ = o.g.widened(pairs, prior, name)[0]
        prob = np.where(y[..., None] > .5, all_prob, 1.-all_prob)
        expected = np.log(prob[..., 2]/prob[..., 0]).sum(1)
        np.testing.assert_allclose(result.diagonal(), expected, atol=1.e-11, rtol=0)
        rotated = [(pairs[i-1][0], pair[1]) for i, pair in enumerate(pairs)]
        mapped = o.crossed(rotated, name, prior, 1., ref)
        np.testing.assert_allclose(mapped, np.roll(result, 1, 1), atol=1.e-11, rtol=0)
