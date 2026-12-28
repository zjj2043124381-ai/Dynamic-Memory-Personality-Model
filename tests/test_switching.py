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

    def test_cube_reproduces_original_and_prior_ablation(self):
        panel = self.panel(7)
        versions = s.versions(panel)
        _, states = s.r.design(panel)
        for code, name in (("111", "linked"), ("110", "noL"),
                           ("101", "noD"), ("011", "noF")):
            np.testing.assert_allclose(versions[code][..., -6:], states[name])
        dev = self.panel(17)
        old = s.predict(dev, panel)
        pred, _ = s.diagnostics(dev, panel)
        for key in ("111", *s.READERS, *s.RIVALS):
            np.testing.assert_allclose(pred[key], old["linked" if key == "111" else key])

    def test_choice_before_update(self):
        panel = np.ones((1, 90, 3))
        panel[0, 80, 1] = -1
        z = {k: np.full((1, 90), float(i)) for i, k in enumerate(s.READERS)}
        _, global_pick = s.choose(z, panel, split=False)
        _, local_pick = s.choose(z, panel, split=True)
        self.assertEqual(global_pick[0, 80:83].tolist(), [0, 3, 3])
        self.assertEqual(local_pick[0, 80:83].tolist(), [0, 0, 3])
        panel[0, 80, :2] = 0
        self.assertEqual(s.choose(z, panel, split=False)[1][0, 81], 0)

    def test_no_probe_as_choice(self):
        x, dev = self.panel(2), self.panel(1)
        h = np.zeros(x.shape[:2])
        x[:, 82, :2] = 0
        h[:, 82] = 1
        res = s.diagnostics(dev, x, h)
        other = s.diagnostics(dev, x, -h)
        for k in res[0]:
            np.testing.assert_allclose(res[0][k][:, :83], other[0][k][:, :83])
        a = s.report(res, x, 80, 47)
        b = s.report(s.diagnostics(dev, x), x, 80, 47)
        self.assertEqual(len(a["contrasts"])+len(b["contrasts"]), 47)
        self.assertEqual(a["choices"], 18)
        self.assertEqual(sum(a["counts"]["local"]), 18)
        with self.assertRaises(ValueError):
            s.report(res, x, 79, 47)
        with self.assertRaises(ValueError):
            s.diagnostics(dev, x, np.ones_like(h))

    def test_switching_controls(self):
        panel = np.ones((1, 90, 3))
        z = {k: np.full((1, 90), float(i)) for i, k in enumerate(s.RIVALS[:4])}
        out, pick = s.choose(z, panel, split=False, readers=s.RIVALS[:4], parity=True)
        self.assertEqual(pick[0, 80:83].tolist(), [0, 0, 3])
        rev, _ = s.choose(z, panel, split=True, readers=s.RIVALS[:4][::-1])
        self.assertEqual(rev[0, 80], 3.)
        self.assertEqual(out[0, 80], 0.)
        dev, x = self.panel(8), self.panel(20)
        first = s.diagnostics(dev, x)
        self.assertEqual(len(s.report(first, x, 80, 47)["matched"]), 12)
        x[:, 86:, :2] *= -1
        second = s.diagnostics(dev, x)
        for key in first[0]:
            np.testing.assert_allclose(first[0][key][:, :87], second[0][key][:, :87])
