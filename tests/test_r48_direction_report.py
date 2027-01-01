"""Cross-check simulated correction costs and direction draws from R48 aggregates."""
import json
from math import hypot, sqrt
from pathlib import Path
import unittest


class DirectionReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "research" / "round48"
        report = json.loads((root / "direction.json").read_bytes())
        cls.fixed = report["fixed_roster"]["panels"]
        cls.panels = report["panels"]
        cls.paired = report["paired"]
        cls.severity = json.loads((root / "severity.json").read_bytes())["panels"]

    def test_veto_prices_per_check_and_fixed_mix_root(self):
        for bank, x in self.fixed.items():
            s = self.severity[bank]["ranked"]
            v, m = x["veto"], x["fixed_means"]
            # Perfect veto inspects every original slot, without backfilling.
            self.assertEqual(v["checked"], s["accepted"])
            self.assertEqual(v["remaining"], v["checked"] - s["corrupt"])
            self.assertAlmostEqual(v["vs_original"], -s["corrupt_gain"]/s["coverage"], 13)
            self.assertAlmostEqual(v["vs_decline"] - v["vs_original"], s["gain_per_accept"], 13)
            g, c, r = m["genuine"], m["corrupt"], m["algebraic_root"]
            self.assertAlmostEqual(g*v["remaining"]/s["n"], s["genuine_gain"], 13)
            self.assertAlmostEqual(c*s["corrupt"]/s["n"], s["corrupt_gain"], 13)
            self.assertAlmostEqual(r*g + (1-r)*c, 0, 13)
            self.assertEqual(m["higher_share_helps"], g > c)
            self.assertEqual(m["feasible_root"], 0 <= r <= 1)
        v = self.fixed["B"]["veto"]
        self.assertTrue(v["vs_decline"] < 0 < v["vs_original"])

    def test_tail_shares_one_order_across_directions_and_banks(self):
        for key in ("changed", "fee_only"):
            self.assertEqual(self.fixed["all"][key], sum(self.fixed[b][key] for b in "AB"))
        tails = {b: x["panel_tail"] for b, x in self.fixed.items()}
        for b, t in tails.items():
            panel = self.panels[b]
            self.assertAlmostEqual(t["mass"], panel["n"]/20)
            self.assertAlmostEqual(t["total"], t["genuine"] + t["corrupt"], 13)
            for k, axis in (("genuine", "fixed_true"), ("corrupt", "fixed_false")):
                self.assertTrue(0 <= t[k]*t["mass"] <= panel[axis]["burden"]*panel["n"] + 1e-12)
        # The pooled worst 5% can allocate tail mass freely across banks.
        self.assertGreaterEqual(tails["all"]["total"]*tails["all"]["mass"],
                                sum(tails[b]["total"]*tails[b]["mass"] for b in "AB"))

    def test_uniform_coin_null_keeps_fee_and_same_people(self):
        scales = {}
        for b, panel in self.panels.items():
            u = panel["uniform_resimulated"]
            # Interpolate to a fair direction coin. Only gross gains cancel.
            null = 2*u["p75"]["gain"] - u["p100"]["gain"]
            self.assertAlmostEqual(null, -.000025*panel["slots"]/panel["n"], 13)
            sd = u["p75"]["coin_sd"]
            scales[b] = sd*panel["n"]
            mean = self.paired["panels"][b]["metrics"]["uniform"]["mean"]
            # Frozen simulation check only. Draws repeat histories, not people.
            self.assertLess(abs(mean - u["p75"]["gain"]), 4*sd/sqrt(self.paired["draws"]))
        self.assertAlmostEqual(scales["all"], hypot(scales["A"], scales["B"]), 13)
