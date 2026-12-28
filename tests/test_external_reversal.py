import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import external_reversal as t


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class TransferTests(unittest.TestCase):
    def panel(self, seed=12):
        rng = np.random.default_rng(seed)
        rows = rng.choice([-1., 1.], size=(3, 90, 3))
        rows[:, 7::9, :2] = 0.
        return rows

    def test_format(self):
        data = b"subject,0,1,2,condition\n0,,1.0,0.0,regular\n"
        a, g = t._table(data, True, 1, 3)
        np.testing.assert_array_equal(a, [[0, 1, -1]])
        self.assertEqual(g.tolist(), ["regular"])
        for dirty in (data.replace(b"1.0", b"2.0"), data.replace(b"0,,", b"1,,"),
                      data.replace(b"regular", b"other"), data.replace(b",1,2", b",2,1")):
            with self.assertRaises(ValueError):
                t._table(dirty, True, 1, 3)
        with self.assertRaises(ValueError):
            t.pilot(data, data)

    def test_suffix_and_layout(self):
        dev, obs = self.panel(), self.panel(31)
        base = t.predict(dev, obs)
        dev[:, 1::2, 2] *= -1
        obs[:, 2::3, 2] *= -1
        other = t.predict(dev, obs)
        self.assertEqual(set(base), set(t.MODELS) | set("ABCD"))
        for k in base:
            np.testing.assert_array_equal(base[k], other[k])
        obs[:, 85:, :2] *= -1
        obs[:, 85, 1] *= -1
        perturbed = t.predict(dev, obs)
        for k in base:
            np.testing.assert_allclose(base[k][:, :86], perturbed[k][:, :86], atol=1e-12)

    def test_delayed_scalar_replay(self):
        # Reconstruct the slow store from all confirmed past displacements,
        # instead of carrying a pending state or recursively aging the store.
        rows = self.panel()[0]
        got = np.stack(list(t.delayed(rows)))
        for j, width in enumerate(t.r.WIDTHS):
            moved = []
            f = m = last = 0.
            for tick, (a, r, _) in enumerate(rows):
                s = n = 0.
                for when, value, amount, confirm in moved:
                    if value*confirm > 0:
                        s += value*.9375**(tick-1-when)
                        n += amount*.9375**(tick-1-when)
                u = .5/(1+n) if last*s > 0 else 0.
                self.assertAlmostEqual(got[tick, j], (f+u*s)/(1+m+u*n), places=13)
                e = a*r
                g = 1-1/width
                if f*e < 0:
                    g *= .125 if last == e else .5
                if a:
                    if moved:
                        moved[-1][-1] = e
                    moved.append([tick, (1-g)*f, (1-g)*m, 0.])
                    last = e
                w = 1+.5*e*f/(1+m)
                f, m = g*f+w*e, g*m+w*abs(a)

    def test_fixed_factorial(self):
        dev, obs = self.panel(), self.panel(78)
        scores = t.predict(dev, obs)
        for i, rows in enumerate(obs):
            stats = np.stack(list(t.r.reads(rows, 32)))
            prev = 0.
            for tick, (a, _, _) in enumerate(rows):
                for j, label in enumerate("ABCD"):
                    self.assertAlmostEqual(scores[label][i, tick], 2*stats[tick, j]+.75*prev)
                if a:
                    prev = a
        self.assertEqual(len(t.PAIRS), 18)
        self.assertEqual(len(set(t.PAIRS)), 18)


if __name__ == "__main__":
    unittest.main()
