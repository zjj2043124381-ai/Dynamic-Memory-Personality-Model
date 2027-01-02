import json
import unittest
from collections import Counter

from research.round59.panels import panel as original
from research.round60 import panels as p


BILLS = dict.fromkeys(p.ARMS[1:], True)


def sample(s, gap, *, active=True, base=.2, ref=.2, **other):
    raw = dict.fromkeys(p.ARMS, ref)
    raw.update(adaptive=base, base=base, extra=.15)
    paid = dict(raw, adaptive=base+gap)
    return s, raw, paid, Counter(reached=int(active), forecasts=1, **other)


class PanelTests(unittest.TestCase):
    def test_unchanged_joint_inference_and_generators(self):
        rows = [sample(i, .01*(i-3), up=i % 2, down=1-i % 2) for i in range(6)]
        old = original(rows, BILLS, 60001)
        new = p.panel(iter(rows), BILLS, 60001)
        self.assertEqual(old, {k: new[k] for k in old})
        self.assertEqual(new, json.loads(json.dumps(new, allow_nan=False)))
        self.assertEqual(set(new["gates"]), set(BILLS))
        self.assertNotIn("extra", new["harm"])

    def test_matching_charges_and_recomposition(self):
        rows = [sample(101, .10), sample(101, -.04), sample(7001, 0., active=False)]
        out = p.panel(rows, None)
        m, u = [out["matched"][s] for s in ("moved", "unmoved")]
        self.assertEqual((m["people"], m["schools"], u["people"]), (2, 1, 1))
        self.assertAlmostEqual(m["adaptive_minus"]["base"]["gap"], .03)
        self.assertAlmostEqual(u["adaptive_minus"]["base"]["gap"], 0.)
        self.assertNotIn("7001", json.dumps(out))
        for k in m["adaptive_minus"]:
            mix = sum(g["people"]*g["adaptive_minus"][k]["gap"] for g in (m, u))
            self.assertAlmostEqual(mix/3, out["arms"][k]["adaptive_minus"]["gap"])

    def test_severity_differs_from_incidence_and_school_weighting(self):
        out = p.panel([sample(10, -.02), sample(10, -.02), sample(11, .1)], {})
        d = out["harm"]["base"]
        self.assertAlmostEqual(d["harm_rate"], 1/3)
        self.assertAlmostEqual(d["mean_harm"], .1)
        self.assertAlmostEqual(d["mean_help"], .02)
        self.assertAlmostEqual(d["gap"], .02)
        self.assertAlmostEqual(d["school_equal_gap"], .04)
        self.assertAlmostEqual(d["school_equal_harm_rate"], .5)
        self.assertEqual((d["schools_net_worse"], d["schools_majority_harmed"]), (1, 1))
        self.assertEqual((d["helped"], d["harmed"], d["tied"]), (2, 1, 0))

    def test_change_in_harm_is_not_a_final_loss_breach(self):
        out = p.panel([sample(1, -.03, base=.21), sample(2, .02, base=.19),
                       sample(3, .03, base=.25), sample(4, .04, base=.18)], {})
        d = out["harm"]["logit"]
        self.assertEqual((d["harmed"], d["newly_harmed"], d["no_longer_harmed"]),
                         (3, 2, 1))
        self.assertAlmostEqual(d["harm_rate_change"], .25)
        self.assertTrue(out["prefix_safety"]["absolute_three"])

    def test_union_of_prefix_failures_distinct_from_base(self):
        data = [sample(2, -.01, up=1, breach_logit=1, breach_window=1),
                sample(3, 0., active=False, breach_window=1),
                sample(5, -.03, down=1)]
        out = p.panel(data, BILLS, 60002)
        d = out["prefix_safety"]
        self.assertTrue(d["relative_to_base"])
        self.assertFalse(d["absolute_three"])
        self.assertEqual(d["by_anchor"], dict(base=0, logit=1, window=2))
        self.assertEqual((d["breached_any"], d["breached_multiple"],
                          d["breached_despite_base_safe"]), (2, 1, 2))
        self.assertTrue(all(not gate["joint"] for gate in out["gates"].values()))
        data[0][-1]["breach_base"] = 1
        d = p.panel(data, {})["prefix_safety"]
        self.assertFalse(d["relative_to_base"])
        self.assertEqual(d["breached_despite_base_safe"], 1)

    def test_empty_subset_never_certified_or_imputed(self):
        out = p.panel([sample(1, 1e-15, active=False)], {})
        m = out["matched"]["moved"]
        self.assertEqual(m["people"], 0)
        self.assertEqual(m["adaptive_minus"], {})
        self.assertIsNone(m["safety"])
        self.assertIsNone(out["harm"]["base"]["mean_harm"])
        self.assertIsNone(out["harm"]["base"]["mean_help"])
        self.assertEqual(out["harm"]["base"]["tied"], 1)
        with self.assertRaises(ValueError):
            p.panel([sample(1, 0., breach_base=2)], {})
