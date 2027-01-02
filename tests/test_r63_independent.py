"""Small hand-computed checks for the independent R63 replay."""
from copy import deepcopy
from math import exp
import unittest

from research.round63 import independent as r


def synthetic():
    # One compulsory recipient in four. Every base predicts 0.5. The first
    # upward action loses, then an upward repair wins more than the debt.
    data = dict(items=[[0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 1, 2]],
                rows=[[2, "a", "test", [], [[0, 0], [1, 1], [2, 1]]],
                      [3, "b", "test", [[1, 1]], [[2, 0]]],
                      [2, "c", "test", [], [[1, 0]]],
                      [3, "d", "test", [], [[0, 1]]]])
    model = dict(frozen=False, mean=[.5]*3, capacity={},
                 first={"1": [100, 50., 95]}, returns={"1": [100, 50., 95]})
    for name, size in zip(r.HEADS, (9, 14, 2, 2), strict=True):
        model[name] = [[0.]*3, [0.]*size]
    return data, model


class IndependentTests(unittest.TestCase):
    def test_fixed_first_stop_and_repair(self):
        data, model = synthetic()
        got = r._derive(data, model)
        first, repair = 330.09e-6, -419.7975e-6
        arms = got["primary"]["arms"]
        self.assertAlmostEqual(arms["first_stop"]["charged"]["mean"], .25+first/12)
        self.assertAlmostEqual(arms["adaptive"]["charged"]["mean"], .25+(first+repair)/12)
        self.assertAlmostEqual(arms["adaptive"]["raw"]["mean"], .25+(first+repair-60e-6)/12)
        self.assertEqual(got["diagnostics"]["initial_harm"], 1)
        self.assertEqual(got["diagnostics"]["large_first"], 0)
        self.assertEqual(got["diagnostics"]["small_first"], 1)
        self.assertIsInstance(got["protection"]["panels"]["moved"]["incremental"]
                              ["first_stop"]["maxima"]["peak"], float)
        self.assertEqual(got["diagnostics"]["crossed"], 1)
        self.assertEqual(got["repairability"]["assigned"]["observed"], 1)
        self.assertEqual(got["repairability"]["large"]["observed"], 0)
        self.assertEqual(got["primary"]["counts"]["repair"], 1)
        moved = got["protection"]["panels"]["moved"]
        self.assertAlmostEqual(moved["risks"]["adaptive_minus_first_stop"]["gap"], repair/3)
        self.assertEqual(moved["risks"]["first_stop_minus_base"]["harmed"], 1)
        self.assertAlmostEqual(moved["incremental"]["base"]["maxima"]["positive"], first)
        self.assertAlmostEqual(moved["incremental"]["first_stop"]["maxima"]["positive"], 0.)
        self.assertAlmostEqual(moved["incremental"]["base"]["maxima"]["positive_reserve"],
                               first+480.2025e-6)

    def test_no_opportunity_is_included(self):
        data, model = synthetic()
        data["rows"][0][4] = [[0, 0]]
        out = r._derive(data, model)
        for key in ("initial_harm", "no_future_slot", "no_return", "oracle_unreachable"):
            self.assertEqual(out["diagnostics"][key], 1)
        self.assertEqual(out["repairability"]["assigned"]["observed"], 0)
        self.assertFalse(out["protection"]["protection"])
        self.assertEqual(out["primary"]["arms"]["adaptive"], out["primary"]["arms"]["first_stop"])

    def test_nonrefundable_and_signed_limits(self):
        _, model = synthetic()
        for debt, positive, reason in ((.0001, .0034, "safety"),
                                       (.0011, .0011, "safety"),
                                       (0., .001, "no_debt"),
                                       (.0001, .001, "repair")):
            self.assertEqual(r._move(model, .5, 3, 1, r.LOW, debt, positive)[1], reason)
        model["returns"]["1"][0] = 19
        self.assertEqual(r._move(model, .5, 3, 1, r.LOW, .0001, 0.)[1], "value")

    def test_inherited_prefix_breach_is_a_veto(self):
        data, model = synthetic()
        model["window"][0] = [-2]*3
        out = r._derive(data, model)["primary"]
        self.assertFalse(out["safety"])
        self.assertGreater(out["counts"]["breach_window"], 0)
        self.assertEqual(out["counts"]["breach_base"], 0)

    def test_frozen_metadata_dimensions_and_recent_state(self):
        data, model = synthetic()
        model["base"][1][0] = 1.
        model["base"][1][1] = -1.
        model["base"][1][3] = 1.
        # Identical numbers across dimensions must not share the same bucket.
        old = [[0, 1]]
        recent = [[1, 0]]
        p = r._forecast(data["items"], model, old, recent, 2)
        self.assertAlmostEqual(p["base"], 1/(1+exp(-(.5/6+.5/5))))
        self.assertEqual(p["window"], .5)
        self.assertEqual(p["ema"], .5)

    def test_fractional_upper_tail_and_ties(self):
        got = r._risk([.05, .02]+[0.]*28)
        self.assertAlmostEqual(got["paired_cvar05"], .04)
        self.assertEqual(got["tied"], 28)
        self.assertEqual(got["harmed"], 2)

    def test_detects_tampering_without_releasing_rows(self):
        data, model = synthetic()
        report = dict(status="PARTIAL", release="BLOCKED", seq=r._derive(data, model))
        receipt = r.check(data, model, report)
        self.assertGreater(receipt["fields_checked"], 100)
        self.assertNotIn("rows", receipt)
        for path in (("diagnostics", "crossed"),
                     ("repairability", "assigned", "observed"),
                     ("primary", "counts", "reached"),
                     ("primary", "arms", "first_stop", "charged", "mean"),
                     ("protection", "panels", "all", "incremental", "base", "maxima", "peak")):
            changed = deepcopy(report)
            field = changed["seq"]
            for part in path[:-1]:
                field = field[part]
            field[path[-1]] += 1
            with self.assertRaises(ValueError):
                r.check(data, model, changed)
        with self.assertRaises(ValueError):
            r.check(data, model, dict(report, release="PASS"))

    def test_rejects_wrong_clock_and_population(self):
        data, model = synthetic()
        with self.assertRaises(ValueError):
            r._derive(data, dict(model, frozen=True))
        data["rows"][0][2] = "fit"
        with self.assertRaises(ValueError):
            r._derive(data, model)
