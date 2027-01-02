"""Hand-calculated R64 decision and tamper tests, no participant records."""
from copy import deepcopy
from math import log
from unittest import TestCase

from research.round64 import independent as m


def fixture(up=False, skip=False):
    # One of four pupils is on the roster, selected by key, not file order.
    items = [[0, 0, 0, 0], [0, 1, 1, 0]]
    f = [100, 50., 70 if up else 30]
    model = dict(mean=[.5, .5], frozen=False, first={"1": f},
                 returns={"0": [100, 30., 0], "1": f})
    for name, width in zip(m.HEADS, (9, 14, 2, 2), strict=True):
        model[name] = [[0., log(.3/.7)], [0.]*width]
    path = [(0, int(not up)), (0, 0), (int(skip), int(up)), (0, 1), (0, int(up)),
            (0, 0), (0, int(up))]
    rows = [(1, k, "test", [], path) for k in ("c", "b", "d", "a")]
    return {"items": items, "rows": rows}, model


class IndependentTests(TestCase):
    def test_first_dose_slot_direction_and_single_return(self):
        for up in (True, False):
            data, model = fixture(up)
            report, events = m._replay(data, model)
            audit = m.check(data, model, report)
            self.assertEqual(audit["people"], 4)
            self.assertEqual(audit["forecasts"], 28)
            self.assertEqual(audit["repairs"]["n"], 1)
            self.assertEqual(audit["repairs"]["up"], int(up))
            self.assertEqual(audit["by_step"]["3"]["hits"], 1)
            self.assertAlmostEqual(events[0][2], .00033009)
            self.assertAlmostEqual(audit["repairs"]["net_gain"], .0004197975)
            arms = report["primary"]["arms"]
            self.assertAlmostEqual(arms["first_stop"]["charged"]["mean"], .25+.00033009/28)
            self.assertAlmostEqual(arms["adaptive"]["charged"]["mean"],
                                   .25+(.00033009-.0004197975)/28)
            self.assertAlmostEqual(arms["adaptive"]["raw"]["mean"],
                                   .25+(.00033009-.0004197975-2*m.FEE)/28)
            self.assertEqual(report["returns"]["all"]["crossed"], 1)

    def test_reachability_veto_keeps_later_opportunity(self):
        data, model = fixture(skip=True)
        report, events = m._replay(data, model)
        self.assertEqual([e[0] for e in events], [5])
        self.assertEqual(report["return_times"], {"3": 0, "5": 1, "7": 0})
        counts = report["primary"]["counts"]
        self.assertEqual(counts["skipped_for_reachability"], 1)
        self.assertEqual(counts["later_return_after_skip"], 1)

    def test_admission_boundaries(self):
        q = m.Offer(-m.MOVE, 20, .45, .00001, 0., -.0003, .0006)
        self.assertEqual(m._admit(.0003, q), "repair")
        self.assertEqual(m._admit(.00030001, q), "not_repayable")
        self.assertEqual(m._admit(.001, q), "safety")
        self.assertEqual(m._admit(0., q), "off")
        for change in (dict(support=19), dict(gain=0.), dict(risk=.450001)):
            self.assertEqual(m._admit(.0002, q._replace(**change)), "value")
        hint = {"0": [100, 0, 0], "1": [100, 0, 1], "2": [100, 100, 1]}
        self.assertGreater(m._offer(.4, hint, m.MOVE).d, 0)
        self.assertLess(m._offer(.7, hint, m.MOVE).d, 0)

    def test_no_debt_no_repair_and_no_exclusion(self):
        data, model = fixture()
        data["rows"][-1][4][0] = (0, 0)
        report, events = m._replay(data, model)
        self.assertEqual(events, [])
        self.assertEqual(m.check(data, model, report)["repairs"], {"n": 0})
        self.assertEqual(report["primary"]["counts"]["first_harm"], 0)
        self.assertEqual(report["primary"]["counts"]["first"], 1)

    def test_negative_repair_tail_includes_adverse_outcome(self):
        data, model = fixture()
        data["rows"][-1][4][2] = (0, 1)
        report, events = m._replay(data, model)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(report["returns"]["all"]["net_gain"], -.0004802025)
        self.assertEqual(report["quoted"]["actual_harm"], 1)
        self.assertAlmostEqual(report["returns"]["after"]["worst"], .0008102925)
        self.assertAlmostEqual(m._tail([4., 1.]+[0.]*28), 3.)

    def test_aggregate_tampering_and_packet_tampering(self):
        data, model = fixture()
        report, _ = m._replay(data, model)
        for mutate in (lambda r: r["primary"]["counts"].update(first=0),
                       lambda r: r["primary"]["arms"]["logit"]["raw"].update(mean=.1),
                       lambda r: r["primary"]["arms"]["base"]["charged"].update(cvar05=.4),
                       lambda r: r["returns"]["down"].update(hits=0),
                       lambda r: r["quoted"].update(actual_damage=float("nan")),
                       lambda r: r["return_times"].update({"3": True}),
                       lambda r: r["protection"]["panels"]["all"]["risks"].pop("adaptive_minus_base")):
            bad = deepcopy(report)
            mutate(bad)
            with self.assertRaises(ValueError):
                m.check(data, model, bad)
        for change in (dict(frozen=True), dict(returns={})):
            with self.assertRaises(ValueError):
                m.check(data, dict(model, **change), report)
        with self.assertRaises(ValueError):
            m.check(dict(data, rows=data["rows"]*2), model, report)

    def test_slot_mixture_is_not_within_slot_performance(self):
        def group(weights, rates):
            hit = sum(n*p for n, p in zip(weights, rates))/sum(weights)
            return dict(repairs=dict(n=sum(weights), hit_rate=hit, break_even=.5,
                                     net_gain=.0009*(hit-.5)),
                        by_step={str(k): dict(n=n, net_gain=.0009*(p-.5))
                                 for k, n, p in zip(m.SLOTS, weights, rates)})
        a = group([1, 2, 3], [.4, .5, .6])
        b = group([3, 2, 1], [.4, .5, .6])
        gap = m.contrast(a, b)
        self.assertAlmostEqual(gap["within"], 0.)
        self.assertAlmostEqual(gap["composition"], gap["gain_difference"])
        c = group([1, 2, 3], [.8, .8, .8])
        self.assertAlmostEqual(m.contrast(c, a)["composition"], 0.)
        with self.assertRaises(ValueError):
            m.contrast(a, group([1, 1, 0], [.5]*3))
