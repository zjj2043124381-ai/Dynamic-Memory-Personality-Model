import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import overlap as o


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class OverlapTests(unittest.TestCase):
    def test_wrong_file_or_shape(self):
        with self.assertRaises(ValueError):
            o.decode(b"not the original table")
        with self.assertRaises(ValueError):
            o.evaluate(np.ones((28, 12)))
        for invalid in (np.nan, np.inf, -.01, 1.01):
            x = np.zeros((29, 12))
            x[-1, -1] = invalid
            with self.assertRaises(ValueError):
                o.contrasts(x)

    def test_direction_and_no_mix(self):
        x = np.array([[.1, .9, .2, .6, .4, .7, .9, .8, .1, .1, .3, .9]])
        prior, delta, other = o.contrasts(x)
        np.testing.assert_allclose(prior, [[.5, .4]])
        np.testing.assert_allclose(delta, [[.3, .1]])
        np.testing.assert_allclose(other, [[0., -.6]])
        x[:, 8:] = .5
        np.testing.assert_allclose(o.contrasts(x)[1], delta)

    def test_signs_count_ties(self):
        a = np.array([[.2, .4], [-.01, .1], [0., 0.], [1e-16, -.1]])
        self.assertEqual(o.sign_table(a), [[1, 0, 0], [0, 1, 1], [1, 0, 0]])

    def test_no_self_prediction(self):
        rng = np.random.default_rng(33)
        x, y = rng.random((2, 9, 2))
        mat = o.projection(x)
        np.testing.assert_array_equal(mat.diagonal(), 0.)
        np.testing.assert_allclose(mat.sum(1), 1.)
        pred = mat @ y
        y[0, :] *= -1
        np.testing.assert_allclose((mat @ y)[0], pred[0])

    def test_direct_ridge(self):
        rng = np.random.default_rng(22)
        x, y = rng.random((2, 6, 2))
        a = o.projection(x) @ y
        for i in range(6):
            train = np.arange(6) != i
            u, v = x[train]*4, y[train]
            dx = u-u.mean(0)
            slopes = np.linalg.solve(dx.T @ dx+4*np.eye(2), dx.T @ (v-v.mean(0)))
            np.testing.assert_allclose(a[i], v.mean(0)+(4*x[i]-u.mean(0)) @ slopes)

    def test_flat_no_leakage_or_false_gain(self):
        x = np.full((6, 2), .6)
        y = np.array([[.2, .1], [.4, .2], [-.1, 0.]]*2)
        result = o.rules(x, y, shuffles=53)
        self.assertEqual(result["p_one_sided"], 1.)
        for block in result["policies"].values():
            self.assertEqual(block["personal"], block["pooled"])
            self.assertEqual(block["guard"][0], 0)
            self.assertGreaterEqual(block["hindsight"][1], block["always"][1])

    def test_cost_and_total_denominator(self):
        x = np.ones((4, 2))*.5
        y = np.array([[.2, .1], [.3, .15], [0., 0.], [-.1, .05]])
        a = o.rules(x, y, shuffles=12)["policies"]
        self.assertAlmostEqual(a["1.0"]["hindsight"][1], .25/4)
        self.assertEqual(a["2.0"]["hindsight"][0], 0)
        self.assertEqual(a["1.0"]["never"], [0, 0., 0., 0.])

    def test_null_and_determinism(self):
        x = np.full((29, 12), .5)
        r = o.evaluate(x)
        self.assertEqual(r["net_signs"], [0, 29, 0])
        self.assertEqual(r["policy"]["p_one_sided"], 1.)
        rng = np.random.default_rng(77)
        x = rng.random((29, 12))
        self.assertEqual(o.evaluate(x), o.evaluate(x))

    def test_one_answer_is_not_two_independent_edits(self):
        x = np.full((29, 20), .5)
        r = o.stress(x)
        self.assertEqual(r["one_per_person"]["both"], [0, 0])
        self.assertEqual(r["one_per_person"]["net_positive"], [0, 29])
        self.assertEqual(r["one_total"]["cases"], 29*8)
        np.testing.assert_allclose(r["one_per_person"]["net_mean"], [-1/30, 1/30])

    def test_perturbations_at_ceiling_and_floor(self):
        x = np.zeros((29, 20))
        x[:, [5, 6]] = 1.
        r = o.stress(x)
        self.assertEqual(r["one_total"]["cases"], 29*4)
        self.assertEqual(r["one_per_person"]["both"], [29, 29])
        x[:, 8] = .12345
        with self.assertRaises(ValueError):
            o.stress(x)
        with self.assertRaises(ValueError):
            o.stress(x[:, :12])

    def test_extra_columns_never_enter_policy(self):
        x = np.random.default_rng(6).integers(0, 31, (29, 20))/30
        x[:, 12:] = .5
        a = o.stress(x)
        x[:, 12:] = np.random.default_rng(11).integers(0, 29, (29, 8))/28
        b = o.stress(x)
        self.assertNotEqual(a["paired_t"], b["paired_t"])
        self.assertEqual(a["one_per_person"], b["one_per_person"])
        self.assertEqual(a["one_total"], b["one_total"])
