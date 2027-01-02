"""One-shot recovery bounds. Synthetic inputs and no access to respondent data."""
from itertools import product
import json
from math import isfinite
from unittest import TestCase

from research.round64.paired import summarize


class TestMatchedRecovery(TestCase):
    def test_two_directions_and_no_direction_substitution(self):
        records = [(.0004, .5, .00045, 1), (.0005, .5, -.00045, 0),
                   (.0006, .5, .00045, 0)]
        s = summarize(iter(records))
        self.assertEqual(s["before"]["harmed"], 3)
        self.assertEqual(s["after"]["harmed"], 2)
        self.assertAlmostEqual(s["all"]["net_gain"], .0001197975)
        self.assertEqual(s["all"]["crossed_rate"], 1/3)
        self.assertEqual(s["all"]["feasible"], 1)
        self.assertEqual(s["all"]["net_improved"], 2)
        self.assertAlmostEqual(s["up"]["net_gain"], -.0000302025)
        self.assertAlmostEqual(s["down"]["net_gain"], .0004197975)
        self.assertIsNone(s["down"]["reached_given_feasible"])
        self.assertEqual(s["down"]["hits"], 1)
        self.assertEqual(s, summarize(reversed(records)))
        json.dumps(s, allow_nan=False)

    def test_observed_gain_is_always_against_stop(self):
        for p, d, y in product((.1, .25, .9), (-.1, -.02, .003, .1), (0, 1)):
            out = summarize([(.02, p, d, y)])
            gain = (p-y)**2-(p+d-y)**2-.00003
            self.assertAlmostEqual(out["all"]["net_gain"], gain)
            self.assertAlmostEqual(out["after"]["mean"], .02-gain)
            self.assertAlmostEqual(out["paired_tail5"], -gain)
            self.assertAlmostEqual(out["break_even_fee"], gain+.00003)

    def test_equality_is_repayment_and_selector_can_reopen_harm(self):
        # At p=.5 and d=.01 the raw favourable gain is .0099 exactly.
        out = summarize([(.00987, .5, .01, 1)])
        self.assertEqual(out["all"]["crossed"], 1)
        self.assertEqual(out["after"]["mean"], 0)
        self.assertEqual(out["repay_all_fee"], .00003)
        self.assertEqual(out["down"], {"n": 0})
        self.assertEqual([a["harmed"] for a in out["selection"]], [0, 1, 1, 1])
        self.assertEqual([a["extra_fee"] for a in out["selection"]],
                         [0., .000015, .00003, .00006])

    def test_favourable_outcome_can_be_net_harmful(self):
        s = summarize([(.0001, .999, .001, 1)])
        self.assertEqual(s["up"]["hits"], 1)
        self.assertGreater(s["up"]["break_even_hit_rate"], 1)
        self.assertLess(s["selection_headroom"], 0)
        self.assertEqual(s["all"]["feasible"], 0)
        self.assertEqual(s["after"]["harmed"], 1)

    def test_threshold_requires_dose_weighting(self):
        # Two small hits, one large miss.
        out = summarize([(.01, .5, .01, 1)]*2+[(.01, .5, -.08, 1)])["all"]
        self.assertEqual(out["hits"], 2)
        self.assertAlmostEqual(out["dose_weighted_hit_rate"], .2)
        self.assertGreater(out["break_even_hit_rate"], .2)
        self.assertLess(out["net_gain"], 0)
        self.assertAlmostEqual(out["net_gain"],
                               2*.1*(.2-out["break_even_hit_rate"])/3)

    def test_attainable_bounds_for_every_label_vector(self):
        moves = [(.03, .75, -.08), (.06, .4, .07), (.003, .8, .005)]
        realizations = [summarize([(*event, bit) for event, bit in zip(moves, bits)])
                        for bits in product((0, 1), repeat=len(moves))]
        bounds = realizations[0]["bounds"]
        for result in realizations:
            self.assertEqual(result["bounds"], bounds)
        for metric in ("mean", "harmed", "tail5", "worst"):
            values = [out["after"][metric] for out in realizations]
            self.assertEqual(min(values), bounds["best"][metric])
            self.assertEqual(max(values), bounds["worst"][metric])

    def test_lower_incidence_can_hide_larger_tail(self):
        rows = [(.0004, .5, .00045, 1)]*29+[(.0004, .5, .00045, 0)]
        out = summarize(rows)
        self.assertEqual(out["after"]["harmed"], 1)
        tail = (.0008802025-.5*.0000197975)/1.5
        self.assertAlmostEqual(out["after"]["tail5"], tail)
        self.assertGreater(out["tail_gap"], 0)
        self.assertGreater(out["all"]["net_gain"], 0)

    def test_paired_tail_is_not_a_difference_of_tails(self):
        rows = [(.2, .5, .1, 1), (.01, .5, .05, 0)]
        s = summarize(rows)
        self.assertLess(s["tail_gap"], 0)
        self.assertGreater(s["paired_tail5"], 0)
        self.assertTrue(isfinite(s["all"]["net_gain"]))

    def test_invalid_or_non_action(self):
        with self.assertRaises(ValueError):
            summarize([])
        for row in [(0, .7, .01, 1), (-.001, .2, .01, 1), (1.001, .5, .01, 0),
                    (.01, .7, 0, 1), (.01, .99, .1, 0), (.01, .01, -.1, 0),
                    (.01, 1.1, -.2, 0), (.01, .1, .01, .5), (.01, .1, .1, True),
                    (.01, .1, float("inf"), 0), (.1, float("nan"), .01, 0),
                    (float("-inf"), .1, .01, 0), (.01, .5, .01)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                summarize([row])
