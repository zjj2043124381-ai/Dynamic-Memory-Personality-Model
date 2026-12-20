"""Fictitious dialogue histories for the trainable turn-weight model."""

import unittest

try:
    import numpy as np
    from scipy.special import expit
except ModuleNotFoundError:
    np = None
else:
    from dmpm import turns as t


def row(i=0, y=1, speech=None):
    if speech is None:
        speech = [(0, 2, 1), (1, 3, 6), (0, 3, 64), (1, 5, 55), (0, 6, 0)]
    return (2*i, 2*i+1, y, [2, 0, 1], [1, 3, 2], [3, 5, 4], [4, 3, 5], speech)


def sample(n=60):
    rng = np.random.default_rng(12)
    return [row(i, y=i % 2, speech=[(k % 2, i % 6, int(rng.integers(1024)))
                                    for k in range(i % 6+3)]) for i in range(n)]


@unittest.skipIf(np is None, "requires numpy and scipy")
class TurnTests(unittest.TestCase):
    def test_no_private_values_or_outcome(self):
        a = row()
        b = (999, 998, 0, *a[3:5], a[6], a[5], a[-1])
        for alt in (False, True):
            for x, y in zip(t.turns([a], alt), t.turns([b], alt)):
                np.testing.assert_equal(x, y)

    def test_separate_clocks_and_rotation(self):
        d = t.turns([row()])
        self.assertEqual(d.age.tolist(), [2, 1, 0, 1, 0])
        self.assertEqual(d.group.tolist(), [0, 0, 0, 1, 1])
        np.testing.assert_equal(d.rotated, d.flags[[2, 0, 1, 4, 3]])
        older = t.turns([row()], separate_last=True)
        self.assertEqual(older.age.tolist(), [2, 1, 1])
        np.testing.assert_equal(older.rotated, d.flags[[1, 0, 3]])
        np.testing.assert_equal(older.base, t.matrix([row()])["last"])

    def test_zero_and_one_turn(self):
        d = t.turns([row(speech=[]), row(1, speech=[(1, 2, 7)])])
        for key in t.MODES:
            r = t.Pool(d, key)
            v, dw = r.read(np.zeros(r.z.shape[1]))
            np.testing.assert_equal(v[0], 0)
            np.testing.assert_equal(v[1, :10], 0)
            np.testing.assert_equal(v[1, 10:], d.flags[0])
        older = t.turns([row()], trim=10)
        z, _ = t.Pool(older, "message").read(np.zeros(12))
        np.testing.assert_equal(z, np.zeros((1, 20)))

    def test_mask_keeps_indices_and_lengths(self):
        items = [row(i) for i in range(7)]
        d = t.turns(items)
        mask = np.array([False, True, False, False, True, False, True])
        for a, b in zip(d.take(mask), t.turns([items[i] for i in [1, 4, 6]])):
            np.testing.assert_equal(a, b)
        with self.assertRaises(ValueError):
            d.take(np.array([1, 3]))

    def test_mass_and_zero_gate(self):
        rows = sample()
        d = t.turns(rows)
        for name in ("mean", "recent"):
            out, _ = t.Pool(d, name).read(np.empty(0))
            np.testing.assert_allclose(out, t.matrix(rows)[name][:, -20:], atol=1e-14)
        neutral = t.Pool(d, "neutral").read(np.empty(0))[0]
        for name in ("role", "message", "rotated"):
            p = t.Pool(d, name)
            np.testing.assert_allclose(p.read(np.zeros(p.z.shape[1]))[0], neutral)

    def test_content_changes_only_binding(self):
        a, b = row(), row(speech=[(0, 2, 64), (1, 3, 6), (0, 3, 1), (1, 5, 55), (0, 6, 0)])
        d = t.turns([a, b])
        q = np.r_[0., 0., 3., np.zeros(9)]
        z, _ = t.Pool(d, "message").read(q)
        np.testing.assert_equal(z[0, 10:], z[1, 10:])
        self.assertFalse(np.allclose(z[0, :10], z[1, :10]))
        p = expit(3)
        w = (1-p)*.25+p*2**(-2/6)
        total = 1+w+(.5+2**(-1/6))/2
        self.assertAlmostEqual(z[0, 0], w/total)

    def test_gradients_all_rules_nonuniform_weights(self):
        rows = sample(12)
        y = np.array([r[2] for r in rows])
        d = t.turns(rows)
        f = t.Fold(d, y, np.arange(1., 13.))
        rng = np.random.default_rng(13)
        for mode in t.MODES:
            pool = t.Pool(d, mode)
            x = .2*rng.normal(size=f.n_beta+pool.z.shape[1])

            def obj(params):
                return f.objective(params, pool, .75)

            g = obj(x)[1]
            delta = 1e-5
            numeric = [(obj(x+h)[0]-obj(x-h)[0])/(2*delta) for h in delta*np.eye(len(x))]
            np.testing.assert_allclose(g, numeric, atol=1e-7, rtol=1e-7)

    def test_rescaling_all_weights(self):
        rows = sample()
        d = t.turns(rows)
        y = np.array([r[2] for r in rows])
        w = np.arange(1, len(rows)+1)
        a, b = t.Fold(d, y, w), t.Fold(d, y, w*8)
        np.testing.assert_allclose(a.fit("message"), b.fit("message"), atol=1e-7)

    def test_forecast_isolation(self):
        rows = sample(90)
        d = t.turns(rows)
        people = np.array([r[:2] for r in rows])
        y = np.array([r[2] for r in rows])
        train, test = next(t.folds(people))
        self.assertFalse(set(people[train].ravel()) & set(people[test].ravel()))
        a = t.forecast(d, y, people, ("message",), interventions=True)
        y[test] = 1-y[test]
        b = t.forecast(d, y, people, ("message",), interventions=True)
        for key in ("message", "shift_only", "remove_only"):
            np.testing.assert_allclose(a[key][test], b[key][test], rtol=0, atol=1e-11)
        self.assertTrue(np.isfinite(a["shift_only"]).all())

    def test_invalid(self):
        d = t.turns([row(), row(1)])
        with self.assertRaises(ValueError):
            t.Pool(d, "arbitrary")
        with self.assertRaises(ValueError):
            t.Fold(d, np.ones(2))
        for w in ([1, 0], [1., np.inf], [-1, 0], [1]):
            with self.assertRaises(ValueError):
                t.Fold(d, np.arange(2), np.array(w))
        for v in (-.25, 0, np.inf):
            with self.assertRaises(ValueError):
                t.Fold(d, np.arange(2)).fit("role", v)
        for n in (1, -1, .25, True):
            with self.assertRaises(ValueError):
                t.study([], n)
        for n in (-1, True, .25):
            with self.assertRaises(ValueError):
                t.turns([row()], trim=n)
        with self.assertRaises(ValueError):
            t.turns([row(speech=[(0, 1, 1024)])])

    def test_synthetic_generators_preserve_rate(self):
        rows = sample(45)
        x = t.turns(rows)
        z = t.worlds(x, .72, 2.)
        np.testing.assert_allclose(expit(z).mean(axis=1), .72, rtol=1e-12)
        self.assertGreater(np.linalg.norm(z[0]-z[1]), .1)
        for a, b in ((0., 1.), (1., 1.), (.5, np.inf), (.2, -1)):
            with self.assertRaises(ValueError):
                t.worlds(x, a, b)
        changes = [(r[0], r[1], 1-r[2], *r[3:]) for r in rows]
        np.testing.assert_equal(t.worlds(t.turns(changes), .72, 2.), z)

    def test_simple_testing_oracle(self):
        # A single informative sample: Bayes accuracy equals .8, affinity equals .8.
        v = np.log([[.25], [4.]])
        a = t.known(v, 10000)
        self.assertAlmostEqual(a["ceiling"], .8, places=12)
        self.assertAlmostEqual(a["balanced"], .8, delta=.02)
        np.testing.assert_allclose(a["expected_kl"], [.6*np.log(4)]*2)
        np.testing.assert_allclose(a["choose_content"], [.2, .8], atol=.02)
        equal = t.known(np.tile(v[0], (2, 3)), 7)
        self.assertEqual(equal["choose_content"], [.5, .5])
        self.assertEqual(equal["ceiling"], .5)
        self.assertEqual(equal["mcse"], 0.)
        self.assertEqual(equal["balanced"], .5)

    def test_likelihood_and_tie_accounting(self):
        a = np.array([[[-2., 1.], [1., .5]], [[0., 2.], [0., .5]],
                      [[2., 3.], [1., .5]]])
        stats = t.summarize(a)
        self.assertEqual(stats["draws"], 3)
        np.testing.assert_allclose(stats["choose_content"], [.5, 5/6])
        self.assertAlmostEqual(stats["balanced"], 2/3)
        np.testing.assert_allclose(stats["gains"], [0., 2/3])
        np.testing.assert_allclose(stats["expected_gains"], [2., .5])
        for runs in (-1, 1, True, .1):
            with self.assertRaises(ValueError):
                t.recovery([], runs)

    def test_replay_no_signal_paired_draws(self):
        rows = sample(90)
        x = t.turns(rows)
        z = t.worlds(x, .5, 0.)
        people = np.array([r[:2] for r in rows])
        v = t.replay(x, people, z, 2)
        self.assertEqual(v.shape, (2, 2, 2))
        np.testing.assert_allclose(v[:, 0, :], v[:, 1, :])
        self.assertEqual(t.summarize(v)["balanced"], .5)

    def test_four_prefix_design(self):
        a = t.probe_design()
        self.assertEqual(a["candidates"], 590)
        self.assertEqual(a["positions"], (1, 9, 4, 12))
        self.assertAlmostEqual(a["fixed"], 0.)
        self.assertAlmostEqual(a["dynamic"], -.08449913003007081)
        self.assertEqual(t.probe_design(7)["candidates"], 2)
        for n in (6, 4.5, 40):
            with self.assertRaises(ValueError):
                t.probe_design(n)
        with self.assertRaises(ValueError):
            t.probe_rows((1, 3, 5, 10))

    def test_all_three_turn_windows_cancel(self):
        rows = t.probe_rows(t.probe_design()["positions"])
        histories = [[code for role, size, code in row[-1] if role == 1] for row in rows]
        self.assertEqual({tuple(sorted(x)) for x in histories}, {tuple(sorted(histories[0]))})
        self.assertEqual({x[-1] for x in histories}, {0})
        for size in (1, 2, 3, 4):
            unmatched = 0
            for i in range(14-size):
                windows = [tuple(h[i:i+size]) for h in histories]
                unmatched += sorted([windows[0], windows[3]]) != sorted([windows[1], windows[2]])
            self.assertEqual(unmatched, 0 if size < 4 else 2)

    def test_no_interaction_without_time_or_binding(self):
        d = t.turns(t.probe_rows((1, 9, 4, 12)))
        rng = np.random.default_rng(310)
        for mode in ("role", "mean", "recent", "salience", "neutral"):
            pool = t.Pool(d, mode)
            x = pool.read(rng.normal(size=pool.z.shape[1]))[0]
            self.assertAlmostEqual(t.interaction(x@rng.normal(size=20)), 0., places=12)

    def test_narrow_fits_independent_and_equivariant(self):
        x = t.narrow_features(t.turns(sample(60)), 7)
        y = np.array([r[2] for r in sample(60)])
        targs = np.column_stack((y, 1-y))
        b = t.ridge_fit(x, targs)
        self.assertEqual(b.shape, (3, 2))
        np.testing.assert_allclose(b[:, 0], -b[:, 1], atol=1e-10)
        np.testing.assert_allclose(b[:, :1], t.ridge_fit(x, targs[:, :1]), atol=1e-10)
        gradient = x.T@(expit(x@b)-targs)+np.diag([0., 1., 1.])@b
        self.assertLess(np.max(abs(gradient)), 1e-8)
        for bad in (targs[:, :0], targs[:, 0], targs[:-1], np.zeros_like(targs)):
            with self.assertRaises(ValueError):
                t.ridge_fit(x, bad)

    def test_narrow_candidates_and_matched_truth(self):
        items = sample(90)
        x = t.turns(items)
        truth = t.worlds(x, .5, 2.)
        for i, flag in enumerate((None, 7)):
            a = t.narrow_features(x, flag)
            offset = truth[i]-.6*a[:, 1]-2*a[:, 2]
            self.assertLess(np.ptp(offset), 1e-11)
        people = np.array([r[:2] for r in items])
        z = t.narrow_recovery(x, people, t.worlds(x, .5, 0.), 3)
        self.assertEqual(set(z), {"quantity", "trade"})
        for v in z.values():
            self.assertEqual(v["balanced"], .5)
            self.assertEqual(v["draws"], 3)
            self.assertEqual(v["mcse"], 0.)

    def test_feature_grid_matches_both_endpoints(self):
        items = sample(90)
        d = t.turns(items)
        y = np.array([r[2] for r in items], float)
        who = np.array([r[:2] for r in items])
        mixed = t.forecast(d, y, who, ("role", "message", "neutral"))
        a = t.simplicity(d, y, who, items, mixed)
        self.assertEqual(sum(len(v) for v in a["grid"].values()), 16)
        self.assertAlmostEqual(a["grid"]["count_polarity"]["raw_1"], a["losses"]["neutral"])
        loss = np.logaddexp(0, mixed["neutral"]*(1-2*y)).mean()
        self.assertAlmostEqual(a["grid"]["full_all"]["std_20"], loss, places=7)

    def test_ridge_invalid_inputs(self):
        y = np.arange(4)[:, None] % 2
        x = np.ones((4, 1))
        for ridge in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                t.ridge_fit(x, y, ridge)
        with self.assertRaises(ValueError):
            t.ridge_fit(x*2, y)
        np.testing.assert_equal(t.ridge_fit(x, y), 0)

    def test_weights_and_offsets(self):
        x = np.column_stack((np.ones(6), np.arange(6)-2.5))
        y = np.array([[1, 0], [0, 0], [0, 1], [0, 1], [1, 0], [1, 0]], float)
        w = np.array([1, 4, 2, 1, 1, 3])
        offset = np.arange(y.size).reshape(y.shape)/9
        one = t.ridge_fit(x, y, weight=w, offset=offset)
        two = t.ridge_fit(x, y, weight=w*13, offset=offset + np.array([.24, -1.1]))
        np.testing.assert_allclose(one-two, [[.24, -1.1], [0, 0]], atol=1e-8)
        # The row weights sum to 2n. Duplicating rows thus also doubles the penalty.
        idx = np.repeat(np.arange(len(y)), w)
        np.testing.assert_allclose(one, t.ridge_fit(x[idx], y[idx], ridge=2., offset=offset[idx]))
        for j in range(2):
            ref = t.ridge_fit(x, y[:, [j]], weight=w, offset=offset[:, [j]])
            np.testing.assert_allclose(one[:, [j]], ref, atol=1e-10)

    def test_invalid_offsets_and_weights(self):
        x = np.ones((4, 1))
        y = np.arange(4)[:, None] % 2
        for w in ([1, 0, 1, 1], [1, -1, 1, 1], [1, np.nan, 1, 1], [1, 1, 1], x):
            with self.assertRaisesRegex(ValueError, "weights"):
                t.ridge_fit(x, y, weight=w)
        for shift in (0., x.ravel(), np.hstack([x, x]), x*np.inf):
            with self.assertRaisesRegex(ValueError, "logit"):
                t.ridge_fit(x, y, offset=shift)


if __name__ == "__main__":
    unittest.main()
