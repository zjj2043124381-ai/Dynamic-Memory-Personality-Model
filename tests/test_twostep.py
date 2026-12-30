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
    def test_profile_convergence_is_independent_of_other_priors(self):
        rng = np.random.default_rng(620)
        design = rng.normal(size=(105, 7))
        y = rng.choice([-1., 1.], len(design))
        priors = rng.normal(size=(5, 7))*np.arange(5)[:, None]
        together = t.forecast(design, y, priors)
        separate = np.vstack([t.forecast(design, y, p[None, :]) for p in priors])
        np.testing.assert_allclose(together, separate, rtol=0, atol=1.e-13)
        changed = priors.copy()
        changed[1:] *= -2.
        alternate = t.forecast(design, y, changed)
        np.testing.assert_array_equal(together[0], alternate[0])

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

    def test_phased_prefix_and_time(self):
        rng = np.random.default_rng(9)
        p, q = rng.uniform(.01, .99, size=(2, 31, 63))
        y = rng.choice([-1., 1.], p.shape)
        losses = t.phased(p, q, y)
        bound = np.log(4./3.)*np.linspace(.5, 1., p.shape[1])
        self.assertLessEqual(float(((losses-t.score(p, y)).cumsum(1)-bound).max()), 1e-10)
        np.testing.assert_allclose(t.phased(p, p, y), t.score(p, y))
        y[:, 9:] *= -1.
        np.testing.assert_allclose(t.phased(p, q, y)[:, :9], losses[:, :9])
        with self.assertRaises(ValueError):
            t.phased(p, q, y[:, :1])
        with self.assertRaises(ValueError):
            t.phased(p, q, y*0)

    def test_protection_does_not_disable_fresh_evidence(self):
        a = np.full((2, 300), .5)
        b = np.full_like(a, .99)
        y = -np.ones_like(a)
        y[:, -1] = 1.
        g = t.score(a, y)
        old = t.v.guarded_path(a, b, y, .5)[0]
        later = t.phased(a, b, y)
        np.testing.assert_allclose(old[:, -1], g[:, -1], atol=1.e-12, rtol=0.)
        self.assertTrue(np.all(later[:, -1] < g[:, -1]))
        self.assertEqual(t.coverage(g, later, t.score(b, y))["different"], 600)

    def test_paired_contrasts_and_single_arm(self):
        a = np.ones((4, 300))
        b = a-np.arange(4)[:, None]/100.
        self.assertAlmostEqual(t.paired_gain(a, b)["mean"], .015)
        self.assertEqual(t.paired_gain(b, a)["improved"], 0)
        r = t.summary(a, b, np.zeros(4))
        self.assertEqual(r["arms"], [r["net"]])
        self.assertEqual(t.coverage(a, b, b), {"different": 900, "restricted": 0})

    def test_screening_does_not_peek_or_hide_fees(self):
        previous = np.array([.4, -.3, .1, 0.])
        current = np.array([.02, .01, -.01, -.02])
        groups = np.array([1, 1, 2, 2])
        d = t.screen_report(previous, current, groups, draws=35)
        self.assertEqual((d["opened"], d["false_open"], d["missed"]), (2, 1, 1))
        self.assertAlmostEqual(d["screen"]["net"], .0025-t.SCREEN_PRICE)
        self.assertAlmostEqual(d["fixed_fee"]["net"], d["screen"]["net"]-.5*t.v.COST)
        self.assertAlmostEqual(d["random_mean"], -t.SCREEN_PRICE)
        alt = t.screen_report(previous, -current, groups, draws=35)
        self.assertEqual([g["opened"] for g in d["arms"]], [g["opened"] for g in alt["arms"]])
        self.assertEqual(d, t.screen_report(previous, current, groups, draws=35))

    def test_exchange_within_arms_and_no_transfer(self):
        y = np.array([1., 2., 20., 40.])
        d = t.screen_report(np.array([1., 1., 0., 0.]), y, np.array([1, 1, 2, 2]), draws=23)
        self.assertAlmostEqual(d["random_mean"], .75-t.SCREEN_PRICE)
        self.assertEqual(d["p"], 1.)
        a = np.zeros((20, 4))
        b = np.ones(20)
        self.assertAlmostEqual(t.transfer_gain(a, b, a, b, np.zeros(4)), -t.v.COST)
        with self.assertRaises(ValueError):
            t.screen_report(y, y[:-1], np.array([1, 1, 2, 2]), draws=23)
        with self.assertRaises(ValueError):
            t.screen(np.zeros(5), a, b)
