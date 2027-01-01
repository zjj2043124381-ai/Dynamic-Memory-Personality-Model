"""Independent two-world checks on the R50 signed correction ledger."""
from math import inf, nan
from unittest import TestCase

from dmpm.direction_limit import identity, radius, risk


class DirectionTests(TestCase):
    def test_radius_against_binary_search(self):
        for k in range(1, 100):
            b = k/100
            for t in (0., 1e-16, .0001, .01, .5, 2.):
                for a in (0., .001, .01, 1.):
                    d = radius(b, a, t)
                    self.assertTrue(0 <= d <= a)
                    for p in (b-d, b+d):
                        self.assertTrue(.01 <= p <= .99)
                        for y in (0, 1):
                            self.assertLessEqual((p-y)**2-(b-y)**2, t+1e-15)
                    lo, hi = 0., min(a, b-.01, .99-b)
                    for _ in range(48):
                        m = (lo+hi)/2
                        if max((b+s*m-y)**2-(b-y)**2
                               for s in (-1, 1) for y in (0, 1)) <= t:
                            lo = m
                        else:
                            hi = m
                    self.assertAlmostEqual(d, lo, places=13)
        self.assertEqual(radius(.01, 1), 0.)
        self.assertEqual(radius(.99, 1), 0.)
        self.assertEqual(radius(.5, .003), .003)
        self.assertGreater(radius(.5, .001, 1e-20), 0.)

    def test_inward_rounding_near_small_shifted_probability(self):
        b = .38791713808760225
        p = b-radius(b, 1., .6)
        self.assertLessEqual((b-p)*((1-b)+(1-p)), .6)

    def test_exact_two_outcome_decomposition(self):
        for b in (.01, .1, .35, .5, .73, .95, .99):
            d = radius(b, .1)
            for shift in (-d, 0., d):
                for eta in (0., .02, .5, .94, 1.):
                    for t in (0., .008, .01, 1.):
                        a = risk(b, shift, eta, t)
                        losses = [((b+shift-y)**2-(b-y)**2, mass)
                                  for y, mass in enumerate((1-eta, eta))]
                        gain = sum(-u*p for u, p in losses if u < 0.)
                        harm = sum(u*p for u, p in losses if u > 0.)
                        prob = sum(p for u, p in losses if u > 0.)
                        large = [(u, p) for u, p in losses if u > 0 and u >= t-1e-14]
                        expected = dict(gain=gain, harm=harm, prob=prob,
                                        severity=harm/prob if prob else 0.,
                                        large_prob=sum(p for u, p in large),
                                        large_harm=sum(u*p for u, p in large))
                        self.assertEqual(a.keys(), expected.keys())
                        for k in a:
                            self.assertAlmostEqual(a[k], expected[k], places=14)
                        for y, (u, _) in enumerate(losses):
                            self.assertAlmostEqual(identity(b, shift, y), u, places=14)
                        self.assertAlmostEqual(harm-gain, shift*(2*(b-eta)+shift))

    def test_rare_adverse_label_and_threshold_tolerance(self):
        a = risk(.95, .005, .94)
        self.assertAlmostEqual(a['prob'], .06)
        self.assertAlmostEqual(a['severity'], .009525)
        self.assertAlmostEqual(a['harm']-a['gain'], .000125)
        self.assertAlmostEqual(a['large_harm'], a['harm'])
        self.assertAlmostEqual(risk(.95, .005, .94, .009525+5e-15)['large_prob'], .06)
        self.assertEqual(risk(.95, .005, .94, .009525+2e-14)['large_prob'], 0.)
        self.assertEqual(risk(.5, 0., .9, 0.)['prob'], 0.)

    def test_opposite_allocations_cancel_linear_but_not_quadratic_cost(self):
        for b1, b2, y1, y2 in ((.42, .8, 1, 0), (.95, .12, 0, 1),
                                (.5, .503, 1, 1)):
            d = min(radius(b1, .005), radius(b2, .005))
            fore = (identity(b1, d, y1)+identity(b2, -d, y2))/2
            back = (identity(b1, -d, y1)+identity(b2, d, y2))/2
            self.assertAlmostEqual((fore+back)/2, d*d)
            self.assertAlmostEqual(fore-back, 2*d*((b1-y1)-(b2-y2)))
        # The last case wins the allocation test yet loses to no adjustment.
        self.assertTrue(0 < fore < back)

    def test_reject_invalid_probabilities_prices_and_labels(self):
        for x in (True, nan, inf, -inf, '1', None):
            for f, args in [(radius, (x, .1)), (radius, (.5, x)), (radius, (.5, .1, x)),
                            (risk, (.5, .01, x)), (risk, (.5, .01, .5, x)),
                            (identity, (.5, x, 1)), (identity, (.5, .01, x))]:
                with self.assertRaises(ValueError):
                    f(*args)
        for f, args in [(radius, (.009, .1)), (radius, (1., .1)), (radius, (.5, -.1)),
                        (radius, (.5, .1, -.1)), (risk, (.5, .01, 1.1)),
                        (risk, (.5, .01, -.1)), (risk, (.5, .01, .2, -.1)),
                        (identity, (.4, .6, 1)), (identity, (.5, -.5, 0)),
                        (identity, (.5, 0., .2))]:
            with self.assertRaises(ValueError):
                f(*args)
