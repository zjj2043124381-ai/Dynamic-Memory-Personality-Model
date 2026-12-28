import io
import unittest
import zipfile

try:
    import numpy as np
    import scipy
except ImportError:
    np = None

if np is not None:
    from dmpm import twostep as t


@unittest.skipIf(np is None, "requires NumPy and SciPy")
class TestTwoStep(unittest.TestCase):
    def test_decode_strict_action_state_outcome_clock(self):
        data = (b"0 :trial-1\n1 :triggered Up\n2 :triggered Right\n3 :ons_msNoRwrd\n"
                b"4 :trial-2\n5 :triggered Down\n6 :triggered Left\n7 :ons_msReward\n")
        np.testing.assert_array_equal(t.decode(data, 2), [[1, -1, -1], [-1, 1, 1]])
        with self.assertRaises(ValueError):
            t.decode(data.replace(b"Up", b"Left"), 2)
        with self.assertRaises(ValueError):
            t.decode(data)

    def test_no_arbitrary_archive(self):
        s = io.BytesIO()
        with zipfile.ZipFile(s, "w") as f:
            f.writestr("root/other", "wrong")
        with self.assertRaisesRegex(ValueError, "pinned"):
            t.load(s.getvalue())

    def test_cues_are_pre_choice(self):
        rows = np.random.default_rng(7).choice([-1., 1.], (35, 3))
        a = t.before(rows)
        rows[8:] *= -1
        b = t.before(rows)
        for k in t.v.MODELS:
            np.testing.assert_array_equal(a[k][:9], b[k][:9])
            self.assertEqual(a[k][0, 6], 0.)
            self.assertAlmostEqual(a[k][1, 6], rows[0, 0]*rows[0, 2]/3)

    def test_batched_matches_scalar_prefix_refits(self):
        rng = np.random.default_rng(45)
        x = rng.normal(size=(32, 8))
        y = rng.choice([-1., 1.], 32)
        p = rng.normal(size=(5, 8))
        f = t.forecast(x, y, p)
        ref = t.v.online_row(x, y, p, probabilities=True)
        np.testing.assert_allclose(f, ref, atol=1e-8, rtol=0)
        y[8:] *= -1
        np.testing.assert_allclose(f[:, :9], t.forecast(x, y, p)[:, :9])

    def test_mismatch_is_within_group_only(self):
        a = np.array([[1., 3., np.nan, np.nan], [2., 1., np.nan, np.nan],
                      [np.nan, np.nan, 1., 5.], [np.nan, np.nan, 4., 1.]])
        groups = np.array([1, 1, 2, 2])
        stats = t.pairing(a, groups, draws=50)
        self.assertAlmostEqual(stats["mean"], 2.5)
        self.assertEqual(stats["improved"], 4)
        self.assertEqual(t.pairing(a, groups, draws=50), stats)
        for invalid in (np.zeros_like(a), a[:, :-1]):
            with self.assertRaises(ValueError):
                t.pairing(invalid, groups)

    def test_recovery_prices_identity_and_limit_every_prefix(self):
        rng = np.random.default_rng(47)
        u, v = rng.uniform(.0001, .9999, size=(2, 8, 100))
        y = rng.choice([-1., 1.], u.shape)
        common = t.score(u, y)
        same = t.recover(u, u, y)
        np.testing.assert_allclose(same, common)
        r = t.summary(common, same, np.repeat([1, 2], 4))
        self.assertAlmostEqual(r["net"], -t.v.COST)
        self.assertEqual(r["improved"], 0)
        losses = t.recover(u, v, y)
        self.assertLessEqual(float((losses-common).cumsum(1).max()), np.log(4/3)+1e-9)
        np.testing.assert_allclose(t.recover(1-u, 1-v, -y), losses, atol=1e-9)
        y[:, 30:] *= -1
        np.testing.assert_allclose(losses[:, :30], t.recover(u, v, y)[:, :30])

    def test_no_profiles_priced_as_free(self):
        y = np.ones((8, 300))
        g = np.tile([1, 2], 4)
        d = t.summary(y, y-.002, g)
        self.assertAlmostEqual(d["net"], .001)
        self.assertAlmostEqual(d["fee_limit"], .002)
        self.assertAlmostEqual(d["later"], .001)
        self.assertEqual(d["improved"], 8)

    def test_refuse_broken_data(self):
        with self.assertRaises(ValueError):
            t.before(np.ones((3, 4)))
        with self.assertRaises(ValueError):
            t.forecast(np.eye(3), np.zeros(3), np.eye(3))
        with self.assertRaises(ValueError):
            t.evaluate(np.ones((3, 2, 3)), np.ones((4, 2, 3)), np.ones((4, 2, 3)), np.array([1, 1, 2, 2]))
