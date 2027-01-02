import json
import unittest

from dmpm import recoverable as m
from research.round58 import matched


def events(bits):
    return [[0, int(b)] for b in bits]


def policy(branch):
    prior = {"weights": [int(p == .5) for p in m.GRID], "home": 0.}
    values = {b: [.002 if b == branch else .001, 0., 0.] for b in m.BRANCHES}
    table = {f"{sign}/{j}/pool": values for j in range(3) for sign in (-1, 1)}
    return {"prior": prior, "table": table}


class MatchedTests(unittest.TestCase):
    def test_common_entry_truncated_block(self):
        rows = [[0, events("1111")], [1, events("00")]]
        x = matched.report(rows, policy("hold"))
        self.assertEqual(json.loads(json.dumps(x, allow_nan=False)), x)
        self.assertEqual((x["status"], x["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(x["truncated"]["lengths"], {"1": 1})
        self.assertEqual(x["all"]["people"], 2)
        self.assertEqual(x["all"]["recipients"], 1)
        self.assertEqual(x["complete"]["branches"], {})
        for b in x["all"]["branches"].values():
            self.assertAlmostEqual(b["gain_per_block"], .003-.003**2-.000030)
            self.assertEqual(b["vs_exit"]["gain_per_block"], 0.)
            self.assertEqual(b["moves"], 1)

    def test_reselect_uses_previous_three_and_not_current(self):
        # Two hits and a miss, then miss. The next direction is negative.
        for branch in m.BRANCHES:
            x = matched.report([[0, events("11000")]], policy(branch))
            trial = x["short"]["branches"]
            self.assertEqual(trial["chosen"], trial[branch])
            self.assertAlmostEqual(trial["hold"]["vs_exit"]["gain_per_block"], -.003034)
            self.assertAlmostEqual(trial["reselect"]["vs_exit"]["gain_per_block"], .002966)
            self.assertEqual(trial["oracle"]["gain_per_block"], trial["reselect"]["gain_per_block"])
            self.assertEqual(trial["exit"]["harmed_people"], 1)

    def test_prefix_limit_and_selected_action_checks(self):
        seq = events("111000")
        model = policy("hold")
        p = matched.report([(0, seq)], model)["all"]["branches"]["chosen"]
        self.assertEqual(p["retreats"], 1)
        self.assertAlmostEqual(p["gain_per_block"], -.00760025)
        self.assertLessEqual(p["max_reserve"], .008)
        trace = list(m.corrections(seq, model, "adaptive", {}, m.compile_menu(model["table"])))
        trace[-1] = trace[-1]._replace(fee=0.)
        with self.assertRaises(ValueError):
            matched._fork(seq, trace, 2, "hold")

    def test_equal_people_and_matched_oracle(self):
        rows = [(0, events("1111111111")), (1, events("11100")), (1, events("00"))]
        out = matched.report(rows, policy("hold"))
        self.assertEqual(out["short"]["people"], 2)
        self.assertEqual(out["all"]["lengths"], {"3": 2, "2": 1, "1": 1})
        tab = out["all"]["branches"]
        hold = tab["hold"]
        a = .003-.003**2-.000030
        b = .003-.003**2-.000025
        c = -.003-.003**2-.000030
        d = -.003-.003**2-.000025
        self.assertAlmostEqual(hold["gain_per_recipient_block"], ((3*a+4*b)/3 + c+d)/2)
        self.assertAlmostEqual(hold["gain_per_block"], (3*a+4*b+c+d)/4)
        self.assertAlmostEqual(hold["vs_exit"]["gain_per_panel_forecast"], (4*b/9+d/4)/3)
        self.assertEqual(hold["vs_exit"]["harmed_people"], 1)
        self.assertEqual(hold["vs_exit"]["helped_people"], 1)
        self.assertEqual(tab["oracle"]["vs_exit"]["harmed_people"], 0)
        self.assertNotIn("estimated_per_block", tab["oracle"])

    def test_declines_excluded_and_budget_inherited(self):
        model = policy("hold")
        data = [(0, events("1110001111"))]
        out = matched.report(data, model)
        self.assertEqual(out["all"]["blocks"], 1)
        for v in model["table"].values():
            v["exit"] = [0., 1., .01]
        self.assertEqual(matched.report(data, model)["all"]["blocks"], 0)
        with self.assertRaises(ValueError):
            matched.report([], model)
