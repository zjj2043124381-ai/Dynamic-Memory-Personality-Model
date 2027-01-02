import json
from collections import Counter
import unittest
from unittest.mock import patch

from research.round59 import panels as p


BILLS = dict.fromkeys(p.ARMS[1:], True)


def entry(school, loss, reached=True, **kwargs):
    raw = dict.fromkeys(p.ARMS, .2)
    raw.update(adaptive=loss, extra=.05)
    return school, raw, raw.copy(), Counter(forecasts=1, reached=int(reached), **kwargs)


def good_bounds(scores, blocks, banks, targets, *, draws, seed):
    assert tuple(scores) == p.ARMS and draws == 2000 and seed == 59001
    assert all(("A" if k % 2 == 0 else "B") == b for k, b in zip(blocks, banks))
    return {a+"-"+b: dict(mean=dict(upper=-.01), tail=dict(upper=.001),
                          paired=dict(upper=.01), incidence=dict(upper=.49),
                          bank_means=dict(A=-.01, B=-.02)) for a, b in targets}


class PanelTests(unittest.TestCase):
    def test_equal_people_vs_equal_schools_and_controls(self):
        data = [entry(2, .1, up=1), entry(2, .1, down=1), entry(9, .4, other=3)]
        out = p.panel(data, None)
        self.assertEqual((out["people"], out["schools"]), (3, 2))
        self.assertEqual(out["counts"]["other"], 3)
        self.assertEqual(out["gates"], {})
        self.assertTrue(out["coverage"])
        self.assertTrue(out["safety"])
        z = out["arms"]["base"]["adaptive_minus"]
        self.assertAlmostEqual(z["gap"], 0.)
        self.assertAlmostEqual(z["equal_school"], .05)
        self.assertAlmostEqual(z["worst_deletion"], .2)
        self.assertAlmostEqual(z["paired"]["cvar05"], .2)
        self.assertEqual((z["harmed"], z["helped"]), (1, 2))
        self.assertEqual(out["arms"]["extra"]["vs_base"]["helped"], 3)
        self.assertEqual(out["arms"]["extra"]["adaptive_minus"]["harmed"], 3)

    @patch.object(p, "assess", good_bounds)
    def test_each_anchor_can_block_the_joint_gate(self):
        data = [entry(2, .05, up=1), entry(3, .10, down=1)]
        for a in p.ANCHORS:
            data[0][3]["breach_"+a] = 1
            out = p.panel(data, BILLS, 59001)
            self.assertFalse(out["safety"])
            self.assertTrue(all(d["prediction"] and not d["joint"] for d in out["gates"].values()))
            data[0][3]["breach_"+a] = 0
        out = p.panel(data, dict(BILLS, ema=False), 59001)
        self.assertEqual(sum(g["joint"] for g in out["gates"].values()), 5)
        self.assertNotIn("extra", out["gates"])
        self.assertFalse(out["gates"]["ema"]["process"])

    @patch.object(p, "assess", good_bounds)
    def test_coverage_uses_people_and_both_directions(self):
        data = [entry(2, .1, up=1), entry(3, .08, down=1)] + [entry(5, .2, False)]*38
        self.assertTrue(p.panel(data, BILLS, 59001)["coverage"])
        self.assertFalse(p.panel(data+[data[-1]], BILLS, 59001)["coverage"])
        data[1][3]["down"] = 0
        self.assertFalse(p.panel(data, BILLS, 59001)["gates"]["base"]["joint"])

    @patch.object(p, "assess", good_bounds)
    def test_drop_school_and_raw_strict(self):
        data = [entry(2, .1, up=1), entry(3, .2, down=1)]
        data[0][1]["logit"] = .1
        data[1][1]["logit"] = .2
        out = p.panel(data, BILLS, 59001)
        self.assertFalse(out["gates"]["base"]["checks"]["deletion"])
        self.assertFalse(out["gates"]["logit"]["checks"]["raw"])

    def test_real_resampling_and_degenerate_bound(self):
        data = [entry(i, .1, up=i%2, down=1-i%2) for i in range(4)]
        out = p.panel(data, BILLS, 59002)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertEqual(out["gates"]["base"]["bounds"]["mean"]["upper"], 1.)
        self.assertFalse(out["gates"]["base"]["prediction"])
        self.assertFalse(out["gates"]["base"]["joint"])

    def test_incomplete_panels_fail_closed(self):
        sample = entry(2, .1)
        self.assertIsNone(p.panel([sample], {})["arms"]["base"]["adaptive_minus"]["worst_deletion"])
        with self.assertRaises(ValueError):
            p.panel([sample], BILLS, 59001)
        with self.assertRaises(ValueError):
            p.panel([sample], {}, 59001)
        with self.assertRaises(ValueError):
            p.panel([], {})
        with self.assertRaises(ValueError):
            p.panel([entry(2, .1, breach_window=3)], {})
        del sample[2]["extra"]
        with self.assertRaises(ValueError):
            p.panel([sample], {})
