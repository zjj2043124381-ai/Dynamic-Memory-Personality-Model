"""Synthetic R61 prefix accounting, no fitted models or personal data."""
from itertools import product
import json
import unittest

from research.round61 import risk


def step(y, delta=0., *, first=False, b=.5, fee=.000030, logit=None, window=None):
    f = b+delta if first else b
    bill = fee if delta else 0.
    return (b, f, b if logit is None else logit, b if window is None else window,
            b+delta, y, bill if first else 0., bill)


class RiskTests(unittest.TestCase):
    def test_first_stop_both_pay_and_recovery_increment(self):
        p = [step(1, .002, first=True), step(1), step(0, .001)]
        audit = risk.audit([p, [step(0)]])
        self.assertEqual((audit["status"], audit["release"]), ("PARTIAL", "BLOCKED"))
        json.dumps(audit, allow_nan=False)
        panels = audit["panels"]
        self.assertEqual(panels["short"]["people"], 1)
        self.assertEqual(panels["short_moved"]["people"], 0)
        self.assertFalse(panels["short_moved"]["protection"])
        r = panels["moved"]["risks"]
        self.assertAlmostEqual(r["first_stop_minus_base"]["gap"], -1966e-6/3)
        self.assertAlmostEqual(r["adaptive_minus_base"]["gap"], -935e-6/3)
        self.assertAlmostEqual(r["adaptive_minus_first_stop"]["gap"], 1031e-6/3)
        whole = panels["all"]["risks"]["adaptive_minus_first_stop"]
        self.assertAlmostEqual(whole["gap"], 1031e-6/6)
        self.assertEqual(whole["harm_rate"], .5)
        self.assertAlmostEqual(whole["paired_cvar05"], 1031e-6/3)

    def test_single_forecast_and_mandatory_pause_have_no_recovery_advantage(self):
        paths = [[step(y, .0012, first=True)] + [step(0)]*extra
                 for y, extra in product((0, 1), (0, 1))]
        result = risk.audit(iter(paths))
        self.assertFalse(result["protection"])
        for k in ("all", "short", "moved", "short_moved"):
            p = result["panels"][k]
            self.assertEqual(p["risks"]["adaptive_minus_first_stop"]["tied"], 4)
            self.assertFalse(p["both_improve"])

    def test_only_strict_dual_improvement_with_safe_maximum(self):
        improved = [step(0, .0002, first=True), step(0), step(1, .00045)]
        out = risk.audit([improved, [step(0)]])
        self.assertTrue(out["protection"])
        # With 21 pupils, removing many harms may lower the fractional tail
        # even when one new large harm exceeds every original excess.
        worse = [step(0, .0002, first=True), step(0), step(0, .000005, fee=0.)]
        result = risk.audit([improved]*20+[worse])
        self.assertTrue(result["panels"]["all"]["both_improve"])
        self.assertFalse(result["protection"])

    def test_fractional_upper_tail_and_incidence_can_rank_oppositely(self):
        r = risk._risk([.004]+[0.]*19)
        s = risk._risk([.0005]*4+[0.]*16)
        self.assertLess(r["harm_rate"], s["harm_rate"])
        self.assertGreater(r["paired_cvar05"], s["paired_cvar05"])
        self.assertAlmostEqual(r["gap"], .0002)
        self.assertAlmostEqual(s["gap"], .0001)
        self.assertAlmostEqual(risk._tail([.004, .002]+[0.]*19), (.004+.05*.002)/1.05)
        self.assertLess(risk._tail([-.3, -.2]), 0.)

    def test_nonrefundable_reserve_may_fail_before_realized_breach(self):
        path = [step(0, .003, first=True, fee=0.), step(1, .0025, fee=0.),
                step(0, .003, fee=0.), step(1, .0025, fee=0.)]
        report = risk.audit([path])["panels"]["all"]["incremental"]
        b = report["base"]
        self.assertEqual(b["breaches"]["positive_reserve"], 1)
        self.assertEqual(b["breaches"]["signed_reserve"], 0)
        self.assertEqual(b["breaches"]["positive"], 0)
        self.assertEqual(b["tight_breaches"]["positive"], 1)
        self.assertEqual(report["first_stop"]["tight_breaches"]["positive"], 0)
        self.assertEqual(report["first_stop"]["tight_breaches"]["positive_reserve"], 1)

    def test_either_anchor_counts_person_once_and_attributes_new_failure(self):
        # At b=.5 and y=0 the first gap .006951 is below the limit.
        new = [step(0, .002, first=True, logit=.493, window=.493)]
        old = [step(0, .002, first=True, logit=.48)]
        fixed = [step(0, -.002, first=True, logit=.491)]
        a = risk.audit([new, old, fixed])["panels"]["all"]["absolute"]
        self.assertEqual(a["logit"]["vs_base"],
                         dict(original=2, retained=1, new=1, prevented=1))
        self.assertEqual(a["window"]["adaptive"], 1)
        self.assertEqual(a["either"]["adaptive"], 2)
        self.assertEqual(a["either"]["vs_first_stop"]["new"], 0)

    def test_both_labels_before_every_settlement(self):
        for labels in product((0, 1), repeat=5):
            path = [step(y, d, first=i == 0, b=b)
                    for i,(y,d,b) in enumerate(zip(labels, (.0012, 0., -.00045, 0., .00045),
                                                   (.45, .5, .83, .42, .002), strict=True))]
            inc = risk.audit([path])["panels"]["all"]["incremental"]
            for anchor, index in (("base", 0), ("first_stop", 1)):
                signed = pos = peak = rpos = rsign = 0.
                for row in path:
                    b, a = row[index], row[4]
                    fee = row[7] - (row[6] if index == 1 else 0.)
                    ds = [(a-b)*(a+b-2*z)+fee for z in (0, 1)]
                    rpos = max(rpos, pos+max(0., *ds))
                    rsign = max(rsign, signed+max(ds))
                    pos += max(0., ds[row[5]])
                    signed += ds[row[5]]
                    peak = max(peak, signed)
                expected = dict(positive=pos, peak=peak, signed_reserve=rsign,
                                positive_reserve=rpos)
                for k, v in expected.items():
                    self.assertAlmostEqual(inc[anchor]["maxima"][k], v)

    def test_inconsistent_roster_misalignment_and_bad_values(self):
        for paths in ([], [[]], [[step(2)]], [[step(0, b=float("nan"))]],
                      [[step(0, .01, first=True, fee=-1)]], [[step(0, .01)]],
                      [[step(1), step(0, .01)]],
                      [[step(0, .01, first=True), step(1, .01, first=True)]],
                      [[(.5, .501, .5, .5, .501, 1, 0., .000030)]]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                risk.audit(paths)
