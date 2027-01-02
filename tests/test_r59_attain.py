"""R59 free envelopes and independent instantaneous three-anchor checks."""
from copy import deepcopy
import json
from math import inf, nan
import unittest

from research.round59 import attain as a


class EnvelopeTests(unittest.TestCase):
    def test_first_and_later_radii(self):
        event = (.5,.6,.4,1)
        ans = a.report([[event]*3])
        lower = (.498**2+2*.496**2)/3
        self.assertAlmostEqual(ans["all"]["loss"]["lower"],lower)
        self.assertAlmostEqual(ans["first"]["loss"]["lower"],.498**2)
        self.assertAlmostEqual(ans["all"]["loss"]["upper"],(.502**2+2*.504**2)/3)
        self.assertAlmostEqual(ans["all"]["paired"]["logit"]["lower_cvar05"],lower-.16)
        self.assertEqual(ans["all"]["paired"]["logit"]["unreachable"],1)
        self.assertEqual(ans["all"]["paired"]["window"]["unreachable"],0)
        self.assertEqual(ans["long"],ans["all"])
        self.assertIsNone(ans["short"])

    def test_common_room_with_and_without_dose_restriction(self):
        panel = a.report([[(.5,.49,.51,0)]])["first"]
        for kind in ("unrestricted","bounded"):
            self.assertAlmostEqual(panel[kind]["first_extra_max"],.0019)
            self.assertEqual(panel[kind]["first_empty"],1)
        panel = a.report([[(.5,.515,.51,1)]])["first"]
        self.assertEqual(panel["unrestricted"]["empty_rate"],0.)
        self.assertEqual(panel["bounded"]["empty_rate"],1.)
        self.assertAlmostEqual(panel["bounded"]["first_required_mean"],.498**2-.485**2)
        self.assertIsNone(panel["unrestricted"]["first_extra_mean_if_empty"])

    def test_no_debt_carry_and_two_denominators(self):
        hard, easy = (.5,.49,.51,1),(.5,.5,.5,0)
        ans = a.report([[hard],[easy]*3])
        self.assertEqual(ans["short"]["forecasts"],1)
        self.assertEqual(ans["long"]["forecasts"],3)
        self.assertEqual(ans["first"]["forecasts"],2)
        s = ans["all"]["bounded"]
        self.assertEqual((s["empty_forecasts"],s["people_ever_empty"]),(1,1))
        self.assertEqual((s["empty_rate"],s["empty_rate_equal_people"]),(.25,.5))
        self.assertAlmostEqual(s["first_extra_mean"],.00095)
        self.assertAlmostEqual(s["first_extra_mean_if_empty"],.0019)
        self.assertAlmostEqual(ans["all"]["loss"]["lower"],
                               (.498**2+(.498**2+2*.496**2)/3)/2)

    def test_safety_does_not_peek_and_people_do_not_share_balances(self):
        rows = [[(.42,.45,.44,1),(.42,.45,.44,0)],[(.42,.45,.44,1)]]
        out = a.report(rows)
        flipped = a.report([[(p,l,w,1-y) for p,l,w,y in seq] for seq in rows])
        for kind in ("unrestricted","bounded"):
            self.assertEqual(out["all"][kind],flipped["all"][kind])
        self.assertEqual(out["first"]["bounded"]["first_empty"],2)

    def test_clipped_endpoints_and_ties(self):
        panel = a.report([[(.001,0.,0.,0)],[(1.,1.,1.,1)]])["all"]
        self.assertEqual(panel["loss"]["lower"],0)
        self.assertAlmostEqual(panel["loss"]["upper"],(.003**2+.002**2)/2)
        self.assertEqual(panel["paired"]["logit"]["lower_tied"],2)
        self.assertEqual(panel["paired"]["logit"]["unreachable"],0)

    def test_fractional_tail_and_comparator_order(self):
        rows = [[(.5,.9,.6,1)]] + [[(.5,.6,.9,1)] for _ in range(20)]
        d = a.report(rows)["all"]["paired"]["logit"]
        self.assertAlmostEqual(d["lower_max"],.498**2-.1**2)
        self.assertAlmostEqual(d["lower_cvar05"],.498**2-(20*.1**2+.4**2)/21)
        self.assertGreater(d["lower_cvar05"],d["lower_marginal_tail"])

    def test_closed_form_matches_explicit_three_anchor_constraints(self):
        for ps in ((0.,.1,1.),(.2,.9,.1),(.7,.7,.7),(.25,.5,.5)):
            for lo,hi in ((0,1),(.48,.52),(.6,.6)):
                brute = min(max((q-y)**2-(p-y)**2 for p in ps for y in (0,1))
                            for q in (i/4000 for i in range(round(lo*4000),round(hi*4000)+1)))
                self.assertAlmostEqual(a.required(ps,lo,hi),brute)

    def test_invalid_records_and_aggregate_only(self):
        for data in ([],[[]], [[(.5,.5,.5,2)]], [[(nan,.3,.4,1)]],
                     [[(.5,inf,.8,1)]], [[(.4,.5,-.01,1)]]):
            with self.assertRaises(ValueError):
                a.report(data)
        records = [[(.5,.5,.5,1),(.5,.5,.5,0)]]
        saved = deepcopy(records)
        out = a.report(records)
        self.assertEqual(saved,records)
        self.assertEqual(out["release"],"BLOCKED")
        self.assertNotIn("records",json.dumps(out,allow_nan=False))
