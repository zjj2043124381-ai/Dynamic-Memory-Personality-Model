"""Checks for principal-stratum calculations and observation-equivalent worlds."""

import unittest

try:
    import numpy as np
    import scipy.optimize
except ModuleNotFoundError:
    np = None
else:
    from dmpm.retention import CENTERS, bounds, witnesses


@unittest.skipIf(np is None, "optional NumPy and SciPy dependencies")
class RetentionTests(unittest.TestCase):
    def test_strict_closed_form(self):
        b = bounds()
        np.testing.assert_allclose(b["ten_min"], [-8/73, 0], atol=1e-10)
        np.testing.assert_allclose(b["two_days"], [8/73, 16/73])
        np.testing.assert_allclose(b["change"], [8/73, 16/73])
        self.assertLess(b["change"][1], b["two_days"][1] - b["ten_min"][0])

    def test_rounding_takes_distinct_corners(self):
        b = bounds(rounding=.005)
        np.testing.assert_allclose(b["two_days"], [.07/.735, .18/.725])
        self.assertAlmostEqual(b["ten_min"][1], .02/.725)

    def test_strict_is_not_automatic(self):
        self.assertAlmostEqual(bounds(exception=.08)["two_days"][0], 0.)
        self.assertLess(bounds(failed_practice_ok=True)["two_days"][0], 0.)
        self.assertLess(bounds(cohort_gap=None)["two_days"][0], 0.)
        np.testing.assert_allclose(bounds(exception=1, recover=(1, 1))["six_h"], [-1, 1])

    def test_joint_sensitivity(self):
        for gap, rev, rec, tol in [(.03, .02, .01, 0), (.02, .03, .02, .005),
                                   (.04, 0, 0, .005), (0, .01, .03, .005)]:
            b = bounds(rounding=tol, exception=rev, recover=(.02, rec), cohort_gap=gap)
            self.assertAlmostEqual(b["two_days"][0],
                                   (.08 - gap - rev - rec - 2*tol) / (.73 + tol - rev))

    def test_interaction_loses_sign_first(self):
        b = bounds(exception=.04, recover=(.02, .02))
        self.assertAlmostEqual(b["change"][0], 0)
        self.assertAlmostEqual(b["two_days"][0], .02/.69)

    def test_extra_margins_do_not_tighten_endpoint_contrasts(self):
        base = bounds()
        for added in ((.22, .30), (.65, .57), (.50, .45), (.22, .57), (.65, .30)):
            b = bounds(six_h=added)
            for outcome in ("ten_min", "two_days", "change"):
                np.testing.assert_allclose(b[outcome], base[outcome], atol=1e-10)
        with self.assertRaisesRegex(ValueError, "no joint"):
            bounds(six_h=(.21, .35))

    def test_one_recovery_cell(self):
        for r in (.00, .05, .08, .10):
            b = bounds(recover=(1, 1), missed_long=r)
            self.assertAlmostEqual(b["two_days"][0], (.08 - r)/.73)
        with self.assertRaisesRegex(ValueError, "no joint"):
            bounds(missed_long=.01)

    def test_observational_equivalence(self):
        a, b = witnesses()
        for spacing in range(2):
            self.assertCountEqual(map(tuple, a[:, spacing]), map(tuple, b[:, spacing]))
        for w, sign in ((a, -1), (b, 1)):
            self.assertFalse((np.diff(w.astype(int), axis=2) > 0).any())
            self.assertFalse((w[:, 1, 0] & ~w[:, 0, 0]).any())
            group = w[:, :, 0].all(axis=1)
            self.assertEqual(group.sum(), 210)
            np.testing.assert_array_equal(w.sum(axis=0), [[233, 188, 164, 64], [210, 164, 152, 86]])
            np.testing.assert_array_equal(w[group, 1].sum(axis=0) - w[group, 0].sum(axis=0),
                                          [0, -4, 8*sign, 26])

    def test_zero_overlap_or_invalid_inputs(self):
        with self.assertRaises(ValueError):
            bounds((.5, .3, .2, .5, .4, .1))
        for kwargs in [dict(rounding=-.1), dict(recover=(.1,)), dict(exception=1.1),
                       dict(missed_long=float("nan")), dict(six_h=(True, 0)),
                       dict(cohort_gap=False), dict(margins=CENTERS[:4])]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bounds(**kwargs)

    def test_degenerate_population(self):
        b = bounds((1., .5, .5, 1., .8, .1))
        np.testing.assert_allclose(b["two_days"], [-.4, -.4])
        np.testing.assert_allclose(b["change"], [-.7, -.7])
