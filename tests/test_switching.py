import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import switching as s


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class SwitchingTests(unittest.TestCase):
    demo = (b",Rule,Stimulus,Response,Reward,Expected value\n"
            b"0,A,1.000,0.000,1.000,x\n1,B,0.000,0.000,0.000,y\n")

    @staticmethod
    def panel(seed, n=2):
        return np.random.default_rng(seed).choice([-1., 1.], (n, 90, 3))

    def test_only_observed_fields(self):
        obs = s.decode(self.demo, 2)
        np.testing.assert_array_equal(obs, [[-1, 1, 1], [1, -1, -1]])
        altered = self.demo.replace(b",A,", b",B,").replace(b",y", b",1000")
        np.testing.assert_array_equal(obs, s.decode(altered, 2))

    def test_integrity(self):
        for data in (self.demo[:-12], self.demo.replace(b"1,B", b"0,B"),
                     self.demo.replace(b"0.000", b"2.000"), self.demo.replace(b"Rule", b"X")):
            with self.assertRaises(ValueError):
                s.decode(data, 2)
        with self.assertRaises(ValueError):
            s.decode(self.demo)
        with self.assertRaises(ValueError):
            s.cohort([self.demo]*27)
        with self.assertRaises(ValueError):
            s.cohort([str(i).encode() for i in range(27)])
        with self.assertRaises(ValueError):
            s.evaluate(self.panel(3), self.panel(2))

    def test_two_tables_and_key_order(self):
        x = [[1, 1, 1], [-1, -1, -1], [1, -1, 1], [1, 1, -1]]
        motor, values = zip(*s.physical(x))
        np.testing.assert_array_equal(motor, [0, -1, 1, -1])
        up, down = np.array(s.r.RATES).T
        np.testing.assert_allclose(values, [np.zeros_like(up), np.zeros_like(up), up, down])

    def test_same_information_budget(self):
        panel = self.panel(8)
        m = s.matrix(panel)
        for key in m:
            np.testing.assert_array_equal(m[key][..., :8], m["Q"][..., :8])
        np.testing.assert_array_equal(m["base"], m["detail"][..., :-6])
        np.testing.assert_array_equal(m["base"], m["placebo"][..., :-6])
        np.testing.assert_allclose(m["detail"][..., -6:],
                                   m["recover"][..., -6:]-m["unsigned"][..., -6:])
        self.assertTrue(np.any(m["detail"][..., -6:]))
        self.assertEqual(len(set(s.PAIRS)), 25)

    def test_past_only(self):
        dev, panel = self.panel(1), self.panel(9)
        pred = s.predict(dev, panel)
        panel[0, 85:, :2] *= -1
        panel[0, 86:, 2] *= -1
        other = s.predict(dev, panel)
        for key in pred:
            np.testing.assert_allclose(pred[key][0, :86], other[key][0, :86])
            np.testing.assert_allclose(pred[key][1], other[key][1])

    def test_layout_does_not_transfer(self):
        dev, panel = self.panel(6), self.panel(3)
        pred = s.predict(dev, panel)
        dev[..., 2] *= -1
        other = s.predict(dev, panel)
        for key in pred:
            np.testing.assert_allclose(pred[key], other[key])

    def test_physical_log_score(self):
        x = self.panel(2)
        z = np.random.default_rng(4).normal(size=x.shape[:2])
        key = x[..., 0]*x[..., 2]
        p = 1/(1+np.exp(-z*x[..., 2]))
        np.testing.assert_allclose(s.r.nll(x[..., 0], z), -np.log(np.where(key > 0, p, 1-p)))
