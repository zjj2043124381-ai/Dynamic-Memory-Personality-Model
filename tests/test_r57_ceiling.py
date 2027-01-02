"""Synthetic proofs for the W-relative R57 oracle limit."""
import json
import unittest

from research.round57 import ceiling as c


class CeilingTests(unittest.TestCase):
    def test_endpoint_projection_and_clipping(self):
        for w in (0., .001, .4, .7, .999, 1.):
            for y in (0, 1):
                for d in (0., .004, .5, 1.):
                    optimum = min((min(1., max(0., w+z))-y)**2 for z in (-d, d))
                    self.assertAlmostEqual(c.oracle(w, y, d), optimum)
        for args in ((1.1, 1, .2), (.5, 2, .2), (.5, 1, -.1)):
            with self.assertRaises(ValueError):
                c.oracle(*args)

    def test_strictly_failing_lower_endpoint(self):
        data = [[(.5, .16)]]
        for name in ("radius_mean", "radius_every_person"):
            bracket = c._panel(data)[name]
            self.assertLessEqual(bracket["lower"], .1)
            self.assertGreaterEqual(bracket["upper"], .1)
            self.assertAlmostEqual(bracket["upper"]-bracket["lower"], 1e-6)
            self.assertGreater(bracket["gap_lower"], 0)
            self.assertLessEqual(bracket["gap_upper"], 0)

    def test_individuals_and_mean_can_disagree(self):
        # One person's deficit can be hidden by another person's surplus.
        p = c._panel([[(.5, .09)], [(0., .25)]*10])
        self.assertTrue(p["radius_mean"]["already_reachable"])
        self.assertAlmostEqual(p["radius_every_person"]["upper"], .2)
        self.assertEqual(p["unreachable"], 1)
        self.assertEqual(p["below_reference"], 1)
        self.assertAlmostEqual(p["oracle"], .496**2/2)
        self.assertAlmostEqual(p["paired_cvar05"], .496**2-.09)

    def test_two_panels_no_identifier_export(self):
        model = {"mu":.4, "weights":[0.]*10}
        seq = [[i, i, i%2] for i in range(17)]
        out = c.report([(0, seq), (1, seq[:4])], model)
        self.assertEqual(out["short"]["forecasts"], 11)
        self.assertEqual(out["all"]["forecasts"], 19)
        self.assertEqual(out["all"]["logit"], .25)
        self.assertEqual(out["release"], "BLOCKED")
        json.dumps(out, allow_nan=False)

    def test_ties_and_empty_histories(self):
        self.assertEqual(c._panel([[(.504, .25)]])["ties"], 1)
        for cases in ([], [[]]):
            with self.assertRaises(ValueError):
                c._panel(cases)
