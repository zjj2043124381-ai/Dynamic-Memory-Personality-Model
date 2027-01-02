import json
from collections import Counter
import unittest
from unittest.mock import patch

from research.round61 import panels as p


BILLS = dict.fromkeys(p.ARMS[1:], True)


def row(school, adaptive=.1, base=.2, stop=.3, reached=1, **kwargs):
    scores = dict.fromkeys(p.ARMS, .3)
    scores.update(adaptive=adaptive, base=base, first_stop=stop, other=.31)
    return school, scores.copy(), scores, Counter(forecasts=1, reached=reached, **kwargs)


def bounds(scores, schools, banks, targets, *, draws, seed):
    assert tuple(scores) == p.ARMS and draws == 2000 and seed == 61001
    assert targets == [("adaptive", k) for k in p.ARMS[1:]]
    assert banks == ["AB"[s % 2] for s in schools]
    return {"adaptive-"+ref: dict(
        mean=dict(upper=-.01), tail=dict(upper=.001), paired=dict(upper=.01),
        incidence=dict(upper=.49), bank_means=dict(A=-.01, B=-.01))
        for _, ref in targets}


class PanelTests(unittest.TestCase):
    def test_real_joint_draws_and_fractional_tail(self):
        data = [row(i, .25, stop=.25, up=1) for i in range(30)]
        data[0] = row(0, .45, stop=.25, down=1)
        data[1] = row(1, .35, stop=.25)
        out = p.panel(iter(data), BILLS, 61002)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertEqual(set(out["gates"]), set(p.ARMS[1:]))
        self.assertNotIn("other", out["gates"])
        for ref in ("base", "first_stop"):
            actual = out["gates"][ref]["bounds"]
            paired = out["individual"][ref]
            self.assertAlmostEqual(paired["harm_rate"], actual["incidence"]["estimate"])
            self.assertAlmostEqual(paired["paired_cvar05"], actual["paired"]["estimate"])
        stop = out["individual"]["first_stop"]
        self.assertAlmostEqual(stop["maximum_increment"], .20)
        self.assertAlmostEqual(stop["paired_cvar05"], (.20+.5*.10)/1.5)
        self.assertEqual(stop["harm_rate"], 2/30)
        self.assertEqual(out["harm"]["first_stop"]["tied"], 28)
        self.assertEqual(out["individual"]["base"]["harm_rate"], 1.)

    def test_descriptive_matched_and_paid_cost(self):
        a = row(2, .15, up=1)
        a[2]["adaptive"] += .02
        out = p.panel([a, row(1, .15, reached=0)], None)
        self.assertEqual(out["gates"], {})
        self.assertAlmostEqual(out["individual"]["base"]["maximum_increment"], -.03)
        self.assertEqual(out["individual"]["base"]["maximum_harm"], 0.)
        self.assertAlmostEqual(out["matched"]["moved"]["adaptive_minus"]["first_stop"]["gap"], -.13)
        self.assertEqual(out["counts"]["positive_breach"], 0)

    @patch.object(p, "assess", side_effect=bounds)
    def test_one_family_including_stop_and_strict_billing(self, audit):
        data = [row(0, up=1), row(1, down=1)]
        out = p.panel(data, dict(BILLS, first_stop=False), 61001)
        audit.assert_called_once()
        self.assertEqual(sum(v["joint"] for v in out["gates"].values()), 6)
        self.assertTrue(out["gates"]["first_stop"]["prediction"])
        self.assertFalse(out["gates"]["first_stop"]["process"])

    @patch.object(p, "assess", bounds)
    def test_each_prefix_flag_vetoes_every_joint_gate(self):
        for flag in ("breach_base", "breach_logit", "breach_window",
                     "breach_first_stop", "positive_breach"):
            out = p.panel([row(0, up=1), row(1, down=1),
                           row(2, reached=0, **{flag: 1})], BILLS, 61001)
            self.assertFalse(out["safety"])
            self.assertEqual(out["prefix_safety"]["breached_any_limit"], 1)
            self.assertFalse(any(g["joint"] for g in out["gates"].values()))
            self.assertEqual(out["matched"]["unmoved"]["safety"]["breached_any_limit"], 1)
            self.assertEqual(out["matched"]["moved"]["safety"]["breached_any_limit"], 0)
            self.assertEqual(out["prefix_safety"]["absolute_four"], flag == "positive_breach")

    def test_breach_overlap_not_counted_more_than_once(self):
        data = [row(1, breach_first_stop=1, positive_breach=1, breach_window=1),
                row(2, positive_breach=1), row(3, breach_base=1)]
        d = p.panel(data, {})["prefix_safety"]
        self.assertEqual((d["breached_multiple"], d["breached_any"], d["breached_any_limit"]),
                         (1, 2, 3))
        self.assertFalse(d["positive_safe"])
        self.assertEqual(d["breached_despite_base_safe"], 1)

    @patch.object(p, "assess", bounds)
    def test_both_directions_and_reach(self):
        data = [row(0, up=1), row(1, down=1)]+[row(1, reached=0)]*38
        self.assertTrue(p.panel(data, BILLS, 61001)["coverage"])
        self.assertFalse(p.panel(data+[data[-1]], BILLS, 61001)["coverage"])
        data[1][3]["down"] = 0
        self.assertFalse(p.panel(data, BILLS, 61001)["gates"]["first_stop"]["joint"])

    def test_bad_indicators_bills_and_missing_reference(self):
        data = [row(0), row(1)]
        for bill in (None, {}, dict(BILLS, first_stop=1)):
            with self.assertRaises(ValueError):
                p.panel(data, bill, 61001)
        for k in ("breach_first_stop", "positive_breach"):
            with self.assertRaises(ValueError):
                p.panel([row(1, **{k: 2})], {})
        del data[0][1]["first_stop"]
        with self.assertRaises(ValueError):
            p.panel(data, {})
