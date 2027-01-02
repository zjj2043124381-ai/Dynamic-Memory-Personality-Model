"""Aggregate-only R60 cross-checks, independent of the model and the packets."""
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "research" / "round60"
REFS = ("base", "logit", "window", "ema", "equal", "dynamic_q")
FEE = .000030


def read(name):
    return json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))


class AggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = read("results")
        cls.attr = read("attribution")
        cls.synthetic = read("synthetic")
        cls.panels = cls.result["panels"]

    def close(self, left, right):
        self.assertAlmostEqual(left, right, delta=1e-12)

    def test_people_wave_quotas_and_paid_totals(self):
        p, s, l = (self.panels[k] for k in ("all", "short", "long"))
        roster = self.result["roster"].values()
        self.assertTrue(all(reached == size//4 for size, reached in roster))
        self.assertEqual(sum(x for x, _ in roster), p["people"])
        self.assertEqual(sum(y for _, y in roster), p["counts"]["reached"])
        self.assertEqual(s["people"]+l["people"], p["people"])
        self.assertEqual(self.panels["first"]["people"], p["people"])
        self.assertEqual(self.panels["single"]["people"], 2*s["people"]-s["counts"]["forecasts"])
        for key in ("reached", "forecasts", "up", "down", "first", "continue", "recover"):
            self.assertEqual(p["counts"].get(key, 0),
                             sum(q["counts"].get(key, 0) for q in (s, l)))
        for arm in p["arms"]:
            for kind in ("raw", "charged"):
                self.close(p["arms"][arm][kind]["mean"],
                           sum(z["arms"][arm][kind]["mean"]*z["people"] for z in (s,l))/p["people"])

    def test_branch_identities_and_charged_tails(self):
        for key, z in self.attr["panels"].items():
            panel = self.panels[key]
            self.assertEqual(z["people"], panel["people"])
            self.assertEqual(z["schools"], panel["schools"])
            self.assertEqual(z["recipients"], panel["counts"]["reached"])
            self.assertEqual(z["forecasts"], panel["counts"]["forecasts"])
            actual, reverse, fair, half = (z["arms"][x] for x in
                                          ("actual", "reverse", "fair_expectation", "half"))
            self.close((actual["gain"]+reverse["gain"])/2, fair["gain"])
            self.close(half["gain"], .5*actual["gain"]-.25*fair["gain"]-.75*z["fee"])
            self.close(sum(t["gain_contribution"] for t in z["stages"].values()), actual["gain"])
            self.close(sum(t["fee_contribution"] for t in z["stages"].values()), z["fee"])
            squared = sum(t["fee_contribution"]/FEE*(.002 if k=="first" else .001)**2
                          for k,t in z["stages"].items())
            self.close(fair["gain"], -squared-z["fee"])
            candidate = panel["arms"]["adaptive"]
            contrast = panel["arms"]["base"]["adaptive_minus"]
            self.close(actual["gain"], -contrast["gap"])
            self.close(actual["equal_school_gain"], -contrast["equal_school"])
            self.close(z["base"]-actual["gain"], candidate["charged"]["mean"])
            self.close(z["fee"], candidate["charged"]["mean"]-candidate["raw"]["mean"])
            self.close(actual["cvar05_paid"], candidate["charged"]["cvar05"])
            self.close(actual["cvar05_excess"], contrast["paired"]["cvar05"])
            for flag in ("reserve_breaches","positive_reserve_breaches","positive_breaches","prefix_breaches"):
                self.assertEqual(actual[flag], 0)
            self.assertEqual(z["stages"]["first"]["moves"], z["recipients"])
            if key in ("short","single"):
                self.assertEqual(z["stages"]["return"]["moves"]+z["stages"]["continue"]["moves"], 0)
                for mode in ("single_return", "one_step"):
                    self.assertEqual(panel["arms"][mode]["charged"], candidate["charged"])

    def test_incidence_severity_and_school_effects(self):
        for p in self.panels.values():
            for ref in REFS:
                h = p["harm"][ref]
                d = p["arms"][ref]["adaptive_minus"]
                n = p["people"]
                self.assertEqual(h["harmed"]+h["helped"]+h["tied"], n)
                self.close(h["gap"], ((h["mean_harm"] or 0)*h["harmed"]
                                      -(h["mean_help"] or 0)*h["helped"])/n)
                self.close(h["school_equal_gap"], d["equal_school"])
                self.close(h["harm_rate"], d["harmed"]/n)
                self.close(h["harm_rate_change"], (d["harmed"]-p["arms"][ref]["vs_base"]["helped"])/n)
                parts = [z for z in p["matched"].values() if z["people"]]
                self.close(h["gap"], sum(z["people"]*z["adaptive_minus"][ref]["gap"] for z in parts)/n)
                self.assertEqual(d["harmed"], sum(z["adaptive_minus"][ref]["harmed"] for z in parts))

    def test_unrelaxed_thresholds(self):
        for report in (self.result, self.attr, self.synthetic):
            self.assertEqual((report["status"], report["release"]), ("PARTIAL", "BLOCKED"))
        for tag, seed in (("all", 60001), ("short", 60002)):
            p = self.panels[tag]
            self.assertEqual(p["seed"], seed)
            self.assertEqual(set(p["gates"]), set(REFS))
            t = p["counts"]
            coverage = min(t["up"], t["down"]) > 0 and 20*t["reached"] >= p["people"]
            safe = not any(t["breach_"+k] for k in REFS[:3])
            self.assertEqual((coverage, safe), (p["coverage"], p["safety"]))
            self.assertEqual(safe, p["prefix_safety"]["absolute_three"])
            self.assertEqual(t["breach_base"] == 0, p["prefix_safety"]["relative_to_base"])
            for ref, gate in p["gates"].items():
                a, b, ci = p["arms"]["adaptive"], p["arms"][ref], gate["bounds"]
                d = b["adaptive_minus"]
                self.close(ci["mean"]["estimate"], d["gap"])
                self.close(ci["tail"]["estimate"], a["charged"]["cvar05"]-b["charged"]["cvar05"])
                self.close(ci["paired"]["estimate"], d["paired"]["cvar05"])
                self.close(ci["incidence"]["estimate"], d["harmed"]/p["people"])
                checks = dict(raw=a["raw"]["mean"] < b["raw"]["mean"],
                              mean=ci["mean"]["upper"] < 0, tail=ci["tail"]["upper"] <= .001,
                              paired=ci["paired"]["upper"] <= .01,
                              incidence=ci["incidence"]["upper"] < .5,
                              maximum=a["charged"]["maximum"] <= b["charged"]["maximum"],
                              parity=max(ci["bank_means"].values()) < 0,
                              deletion=d["worst_deletion"] < 0)
                self.assertEqual(checks, gate["checks"])
                self.assertEqual(gate["prediction"], all(checks.values()))
                self.assertEqual(gate["joint"], all(checks.values()) and gate["process"] and safe and coverage)

    def test_costly_correct_moves_and_stage_attribution(self):
        acts = self.result["actions"]
        all_steps = self.attr["panels"]["all"]["stages"]
        for tag in ("first", "continue", "recover", "short"):
            item = acts[tag]
            stage = (self.attr["panels"]["short"]["stages"]["first"] if tag == "short"
                     else all_steps["return" if tag == "recover" else tag])
            self.assertEqual(stage["moves"], item["count"])
            self.assertLessEqual(stage["direction_errors"], stage["paid_errors"])
            self.close(stage["paid_error_rate"], item["realized_rate"])
            self.close(stage["mean_harm_if_paid_error"], item["realized_conditional"])
            self.close(stage["mean_move_gain"], item["realized_gain"])
            if tag == "short":
                continue
            parts = [acts[tag+"_"+side] for side in ("up", "down")]
            self.assertEqual(item["count"], sum(z["count"] for z in parts))
            for source in ("expected", "realized"):
                for tail in ("gain", "rate"):
                    key = source+"_"+tail
                    self.close(item[key], sum(z["count"]*z[key] for z in parts)/item["count"])
                rate, cost = source+"_rate", source+"_conditional"
                self.close(item[rate]*item[cost],
                           sum(z["count"]*z[rate]*z[cost] for z in parts)/item["count"])
        self.close(all_steps["first"]["gain_contribution"],
                   -self.panels["all"]["arms"]["one_step"]["vs_base"]["gap"])

    def test_synthetic_units_and_absolute_vs_inherited(self):
        s = self.synthetic
        self.assertEqual(s["fee"], FEE*1e6)
        self.assertEqual(s["cap"], 8000)
        grid = s["grid"]
        self.assertEqual(grid["people"], 3*4*3*2**5)
        self.assertEqual(grid["checked_outcome_branches"], 2*5*grid["people"])
        self.assertEqual(grid["attempted"], grid["moves"]+grid["rejected"])
        self.assertLessEqual(grid["peak_control"], s["cap"])
        slots = s["fixed_slots"]
        self.close(slots["random_two_mean_gain"], -(.002**2+FEE)*1e6/2)
        self.close(slots["random_two_mean_gain"],
                   (slots["aligned"]["mean_gain"]+slots["opposed"]["mean_gain"])/2)
        for case in ("first", "second", "no_move"):
            path = s["examples"][case]
            self.close(path["total"], path["inherited"]+path["controllable"])
            self.assertLessEqual(path["total"], path["allowance"])
        for panel in self.panels.values():
            t = panel["counts"]
            for ref in REFS[:3]:
                self.assertEqual(t["breach_"+ref],
                                 t.get("inherited_"+ref, 0)+t["induced_"+ref]-t["prevented_"+ref])
