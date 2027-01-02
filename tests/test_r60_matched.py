import json
import unittest

from research.round60 import matched as m


UP = (.5, .502, 1, .000030)
BAD = (.5, .502, 0, .000030)
SKIP = (.5, .5, 1, 0.)


def row(s, *steps):
    return s, len(steps), list(steps)


class MatchedTests(unittest.TestCase):
    def test_signed_costs_hold_people_fees_and_clock(self):
        result = m.report([row(1, UP)])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        out = result["panels"]["single"]
        self.assertEqual(result["panels"]["all"], out)
        self.assertEqual(result["panels"]["short"], out)
        self.assertEqual(result["panels"]["long"]["arms"], {})
        for name, gain in (("actual", .001966), ("reverse", -.002034),
                           ("half", .000969), ("fair_expectation", -.000034)):
            z = out["arms"][name]
            self.assertAlmostEqual(z["gain"], gain)
            self.assertAlmostEqual(z["paid"], .25-gain)
            self.assertAlmostEqual(z["cvar05_excess"], -gain)
            self.assertAlmostEqual(z["cvar05_paid"], .25-gain)
        self.assertAlmostEqual(out["arms"]["actual"]["max_reserve"], .002034)
        self.assertEqual(out["arms"]["actual"]["max_prefix"], 0.)
        self.assertEqual(out["arms"]["fair_expectation"]["harm_rate"], 1.)
        self.assertEqual(out["independent_sign_draw"]["harm_rate"], .5)
        self.assertAlmostEqual(out["independent_sign_draw"]["cvar05_excess"], .002034)

    def test_multiple_returns_and_different_horizons(self):
        result = m.report([row(1, UP, BAD, SKIP, BAD, SKIP, UP), row(2, SKIP), row(2, BAD, UP)])
        full = result["panels"]["all"]
        self.assertEqual((full["people"], full["forecasts"], full["recipients"]), (3, 9, 2))
        for name, count in (("first", 2), ("continue", 2), ("return", 2)):
            z = full["stages"][name]
            self.assertEqual(z["moves"], count)
            self.assertAlmostEqual(z["direction_error_rate"], .5)
            self.assertAlmostEqual(z["mean_harm_if_wrong"], .002034)
        self.assertAlmostEqual(full["fee"], .000030*(4/6+0+2/2)/3)
        self.assertAlmostEqual(full["arms"]["actual"]["gain"], -.000034*(4/6+0+1)/3)
        self.assertAlmostEqual(full["stages"]["return"]["gain_contribution"], -.000068/18)
        self.assertIsNone(result["panels"]["short"]["stages"]["return"]["paid_error_rate"])
        self.assertEqual(result["panels"]["short"]["people"], 2)

    def test_pupil_school_and_sign_mass(self):
        p = m.report([row(7, UP, UP), row(2, BAD), row(2, SKIP)])["panels"]["all"]
        z = p["arms"]["actual"]
        self.assertAlmostEqual(z["gain"], (.001966-.002034)/3)
        self.assertAlmostEqual(z["equal_school_gain"], (.001966-.002034/2)/2)
        self.assertAlmostEqual(z["harm_rate"], 1/3)
        self.assertAlmostEqual(z["equal_school_harm_rate"], .25)
        self.assertAlmostEqual(p["independent_sign_draw"]["harm_rate"], (.75+.5)/3)
        self.assertAlmostEqual(p["independent_sign_draw"]["equal_school_harm_rate"], .5)
        self.assertAlmostEqual(m._tail([(3, 1), (1, 29)]), 7/3)

    def test_fees_can_invert_directional_success(self):
        p = m.report([row(1, (.99, .991, 1, .000030))])["panels"]["all"]
        self.assertEqual(p["stages"]["first"]["direction_errors"], 0)
        self.assertEqual(p["stages"]["first"]["paid_errors"], 1)
        self.assertAlmostEqual(p["stages"]["first"]["mean_harm_if_paid_error"], .000011)
        self.assertIsNone(p["stages"]["first"]["mean_harm_if_wrong"])

    def test_paid_prefix_can_breach_despite_final_improvement(self):
        good = (.5, .504, 1, .000030)
        bad = (.5, .504, 0, .000030)
        z = m.report([row(1, bad, bad, good, good, good)])["panels"]["all"]["arms"]
        self.assertGreater(z["actual"]["gain"], 0)
        self.assertEqual(z["actual"]["prefix_breaches"], 1)
        self.assertEqual(z["actual"]["reserve_breaches"], 1)
        self.assertAlmostEqual(z["actual"]["max_prefix"], .008092)
        self.assertEqual(z["half"]["prefix_breaches"], 0)
        z = m.report([row(1, good, good)])["panels"]["all"]["arms"]
        self.assertEqual(z["actual"]["reserve_breaches"], 0)
        self.assertEqual(z["reverse"]["prefix_breaches"], 1)

    def test_no_refund_differs_from_signed_prefix(self):
        good = (.5, .504, 1, .000030)
        bad = (.5, .504, 0, .000030)
        z = m.report([row(2, good, bad, bad)])["panels"]["all"]["arms"]["actual"]
        self.assertEqual(z["prefix_breaches"], 0)
        self.assertEqual(z["reserve_breaches"], 0)
        self.assertEqual(z["positive_breaches"], 1)
        self.assertAlmostEqual(z["max_positive"], .008092)
        z = m.report([row(2, good, bad, good)])["panels"]["all"]["arms"]["actual"]
        self.assertEqual(z["positive_breaches"], 0)
        self.assertEqual(z["positive_reserve_breaches"], 1)

    def test_bad_input_rejected_and_inactive_present(self):
        p = m.report([row(1, SKIP)])["panels"]["all"]
        self.assertEqual(p["recipients"], 0)
        self.assertEqual(p["arms"]["actual"]["harmed"], 0)
        self.assertEqual(p["independent_sign_draw"]["harm_rate"], 0)
        for data in ([], [row(1)], [row(1, SKIP, BAD)], [(1, 2, [UP])],
                     [row(1, (.9, .1, 1, 0))], [row(1, (.5, .5, 1, .001))],
                     [row(1, (.5, .4, 2, 0))], [row(1, (.5, float("nan"), 0, 0))],
                     [row(1, (.5, .4, 0, -.3))], [row(1, *([UP]*9))]):
            with self.assertRaises(ValueError):
                m.report(data)
