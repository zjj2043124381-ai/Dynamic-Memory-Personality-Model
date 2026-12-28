import unittest
from itertools import product
from math import isclose

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from dmpm import interpretation as it


@unittest.skipIf(np is None, "requires NumPy")
class InterpretationTest(unittest.TestCase):
    def test_domain(self):
        base = [.8, .4, 2, .7, 1]
        for i, v in enumerate((1.1, float("nan"), 2.5, .5, 0)):
            args = base.copy()
            args[i] = v
            with self.assertRaises(ValueError):
                it.Case(*args)
        d = it.interpret(it.Case(*base))
        with self.assertRaises(ValueError):
            it.gain(d, fee=-1)
        with self.assertRaises(ValueError):
            it.truth(d, float("nan"))
        with self.assertRaises(ValueError):
            it.directed(d, 0)

    def test_disconnected(self):
        d = it.interpret(it.Case(.8, 0, 0, .8, -1))
        self.assertEqual(d.relation, 0)
        self.assertEqual(d.prior, .5)
        self.assertAlmostEqual(d.belief, .2)
        self.assertEqual(d.after, .8)
        self.assertEqual(it.gain(d), -it.FEE)

    def test_same_input_different_histories(self):
        a, b = [it.interpret(it.Case(.8, w, 2, .8, -1)) for w in (0, .875)]
        self.assertAlmostEqual(a.relation, .5)
        self.assertAlmostEqual(b.relation, 25/29)
        self.assertLess(a.belief, .5)
        self.assertGreater(b.belief, .5)
        self.assertTrue(a.after < .8 < b.after)
        self.assertLess(it.directed(b, 1), b.probe(False))

    def test_independent_joint_table(self):
        # Explicit joint P(U,V,report), separate from the conditional formula.
        for old, message, k in product((-1, 1), (-1, 1), (-1., -.4, 0., 1.)):
            d = it.interpret(it.Case(.6, .625, 1, .85, message, old), bias=0)
            weights = []
            for u, v in product((-1, 1), repeat=2):
                mass = (1+.6*u*old)/2 * (1+k*d.relation*u*v)/2
                weights.append((u, v, mass*(.85 if message == v else .15)))
            z = sum(w for _, _, w in weights)
            expected = [sum(row[2] for row in weights if row[i] == 1)/z for i in (0, 1)]
            np.testing.assert_allclose(it.truth(d, k), expected, rtol=0, atol=1e-14)
            if k == 1:
                self.assertAlmostEqual(d.belief, expected[1])
            p0, p1 = d.probe(False), d.probe(True)
            reward = sum(w*((p0-(u > 0))**2-(p1-(u > 0))**2) for u, _, w in weights)
            self.assertAlmostEqual(reward/z-it.FEE, it.gain(d, k))

    def test_relabel(self):
        for x in (-1, 1):
            a = it.interpret(it.Case(.6, .25, 2, .8, x))
            b = it.interpret(it.Case(.6, .25, 2, .8, -x, -1))
            self.assertAlmostEqual(a.belief, 1-b.belief)
            self.assertAlmostEqual(a.after, b.after)
            self.assertAlmostEqual(it.gain(a), it.gain(b))

    def test_read_then_write(self):
        c = it.Case(.8, .875, 2, .8, -1)
        a, b = it.interpret(c, 0.), it.interpret(c, .75)
        self.assertGreater(b.belief, a.belief)
        self.assertEqual(a.probe(False), b.probe(False))
        self.assertNotEqual(a.probe(True), b.probe(True))
        self.assertTrue(a.after > .8 and b.after > .8)

    def test_direction_and_dead_zone(self):
        for d in it.grid():
            expected = np.sign(it.RULE.response(d.activation))
            actual = np.sign(d.after-d.case.strength)
            if abs(it.RULE.response(d.activation)) < 1.e-12:
                self.assertAlmostEqual(d.after, d.case.strength)
            else:
                self.assertEqual(expected, actual)
            self.assertTrue(0 <= it.directed(d, 1) <= 1)

    def test_versioned_read(self):
        cases = [it.interpret(it.Case(w, .375, 2, .75, 1)) for w in (.2, .6)]
        self.assertEqual(it.architecture(cases)["stale_beliefs"], 1)
        # A full key includes both current memory and the source.
        memo = {d.case: d.belief for d in cases}
        self.assertEqual(len(memo), 2)
        for d in reversed(cases):
            self.assertEqual(memo[d.case], it.interpret(d.case).belief)

    def test_weighted_tie(self):
        take = it.allocate([2., 1., 1., 9.], [True, True, True, False], 2)
        np.testing.assert_array_equal(take, [1., .5, .5, 0.])
        self.assertEqual(it.allocate([0.], [True], 0).sum(), 0.)
        for scores, mask, count in (([1], [False], 1), ([1], [True], -1),
                                    ([np.nan], [True], 1), ([1], [1], 1)):
            with self.assertRaises(ValueError):
                it.allocate(scores, mask, count)

    def test_unseen_grid_and_policy_invariance(self):
        train, test = it.grid(True), it.grid()
        self.assertFalse({d.case.strength for d in train} & {d.case.strength for d in test})
        self.assertFalse({d.case.reliability for d in train} &
                         {d.case.reliability for d in test})
        scores, runs = it.policies(train, test)
        score, mask = scores["balanced_open"]
        picked = it.allocate(score, mask, 100)
        self.assertTrue(isclose(picked.sum(), 100))
        # Different hidden conditional worlds must not affect the allocation.
        for k in (-1., 0., 1.):
            out = it.audit(test, scores, runs, k, 100)
            cells = out["forced"]
            self.assertLessEqual(cells["balanced_open"]["net"], cells["oracle"]["net"]+1e-12)
            self.assertEqual(cells["balanced_restricted"]["agree_count"], 0)
            np.testing.assert_array_equal(picked, it.allocate(score, mask, 100))
            if k == 0:
                self.assertTrue(all(it.gain(d, 0.) < 0 for d in test))

    def test_training_pair_validation(self):
        pair = it.grid(True)[:4]
        with self.assertRaises(ValueError):
            it.fit_scores(pair[::-1], pair, True)

    def test_source_replication_does_not_create_confirmation(self):
        result = it.redesign()["results"]
        # A fair independent report passes the two-sided gate in 18 of 256 cases.
        rate = result["independent"]["edit_rate"]
        self.assertAlmostEqual(rate, 18/256*result["duplicate_null"]["edit_rate"])
        self.assertGreater(result["stable"]["gated_signed"], 0)
        self.assertLess(result["duplicate"]["gated_signed"], 0)
        self.assertLess(result["drift"]["gated_signed"], 0)

    def test_panel_matches_an_independent_scalar_forward_pass(self):
        # Reconstruct preprocessing and do not call fit_scores, audit or policies.
        from math import fsum, tanh
        from unittest.mock import patch

        params = []
        optimizer = it._fit

        def capture(*args, **kwargs):
            weights, outputs = optimizer(*args, **kwargs)
            params.append(weights)
            return weights, outputs

        with patch.object(it, "_fit", capture):
            actual = list(it.panel())
        self.assertEqual(len(actual), 40)
        self.assertEqual(len(params), 2*len(it.SEEDS))
        train = it.grid(True)
        selected = set(np.random.default_rng(283).permutation(len(train)//2)[:len(train)//4])
        features = [train[2*i+int(i in selected)].features() for i in range(len(train)//2)]
        centers = [fsum(col)/len(col) for col in zip(*features)]
        scales = [(fsum((v-m)**2 for v in col)/len(col))**.5
                  for col,m in zip(zip(*features), centers)]
        test = [d for d in it.grid() if d.case.overlap == 2 and d.case.reliability == .85]
        for row, d in zip(actual, test, strict=True):
            inputs = [(v-m)/s for v,m,s in zip(d.features(), centers, scales)]
            estimates = []
            for a,b,c,offset in params[len(it.SEEDS):]:
                units = [tanh(bj+fsum(u*w for u,w in zip(inputs, col)))
                         for bj,col in zip(b, a.T)]
                estimates.append(offset[0]+fsum(v*w for v,w in zip(units, c)))
            self.assertAlmostEqual(row[4], fsum(estimates)/(20*len(estimates)), delta=5.1e-9)

    def test_closed_form_for_all_paired_histories(self):
        for d in it.grid():
            c = d.case
            link = 3*c.bridge/(1+3*c.bridge)
            r = c.overlap/4+(1-c.overlap/4)*link
            a = .5*(1+c.strength)*r
            self.assertAlmostEqual(r, d.relation)
            if a <= .2:
                gate = 0.
            elif a <= .45:
                gate = (.2-a)/.25
            else:
                gate = min(1., (a-.7)/.25)
            m = c.strength*r
            odds = (1+m)/(1-m)*(c.reliability/(1-c.reliability))**(
                c.report*(1+.75*c.report*m))
            self.assertAlmostEqual(d.belief, odds/(1+odds))
            adj = .55*(1-.3*d.belief)*gate
            self.assertAlmostEqual(d.after, c.strength+adj*(
                1-c.strength if adj > 0 else c.strength))
