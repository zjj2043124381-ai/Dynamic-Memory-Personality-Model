"""Cross-check R48 aggregate reports, without raw records or external dependencies."""
import json
from math import fsum, sqrt
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]/"research"/"round48"


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("results", "direction", "severity", "hull", "arrival", "recency"):
            setattr(cls, name, json.loads((ROOT/(name+".json")).read_bytes()))
        cls.c = cls.results["correction"]
        cls.n = cls.c["n"]

    def close(self, x, y):
        self.assertAlmostEqual(x, y, delta=1e-12*max(1, abs(y)))

    def test_scope_and_denominators(self):
        for r in (self.direction, self.severity, self.hull, self.arrival, self.recency):
            self.assertEqual((r["status"], r["release"]), ("PARTIAL", "BLOCKED"))
        for r in (self.direction, self.severity):
            self.assertTrue(r["post_hoc"] and r["synthetic"])
        self.assertFalse(self.direction["refit"] or self.severity["primary_replaced"]
                         or self.severity["deployment_cost_measured"])
        self.assertEqual(self.direction["manifest"], self.severity["original_manifest"])
        self.assertTrue(self.recency["development"] and not self.recency["independent"])
        self.assertEqual(self.severity["pilot_n"], self.recency["tuning_even"]+self.recency["check_odd"])
        grouped = {}
        for row in self.recency["rows"]:
            grouped.setdefault((row["unit"], row["rule"]), []).append(row)
        for group in grouped.values():
            # A choice by the check sample would invalidate even this pilot split.
            self.assertEqual([r for r in group if r["selected"]],
                             [min(group, key=lambda r: (r["tuning_mean"], -r["rho"]))])
        self.assertEqual(self.n, self.hull["support"])
        self.assertEqual(self.n, self.results["risk"]["people"])
        for k in ("slots", "cells", "no_opportunity"):
            self.assertEqual(self.c[k], self.arrival["all"]["daily"][k])
        for k, field in (("days", "days"), ("targets", "steps")):
            total = sum(x[field] for x in self.arrival["support"].values())
            self.assertEqual(total, self.hull["counts"][k])
            self.assertEqual(total, self.results["selection"][k])
        for bank in "AB":
            n = self.arrival["flow"][bank]
            self.assertEqual(n, self.direction["panels"][bank]["n"])
            self.assertEqual(n, self.results["risk"]["sides"][bank]["n"])
            self.assertEqual(n, self.severity["panels"][bank]["ranked"]["n"])

    def test_original_fee_crosses_and_follow_up_denominator(self):
        self.assertEqual(self.c["at_risk"], sorted(self.c["at_risk"], reverse=True))
        for name, p in self.c["policies"].items():
            self.close(p["genuine"]+p["corrupt"], p["accepted"])
            self.close(p["accepted"], {"always": self.n, "never": 0}.get(name, self.c["slots"]))
            for window in ("first", "horizon", "complete"):
                x = p[window]
                self.assertEqual(x["n"], self.c["at_risk"][-1 if window == "complete" else 0])
                self.assertTrue(0 <= x["hurt"] <= x["accepted"] <= p["accepted"]+1e-10)
                if window != "complete":
                    self.close(x["accepted"], p["accepted"])
                self.close(x["fee"], .000025*x["accepted"]/x["n"])
                self.close(x["gain"], x["joint"]-x["fee"])
                self.close(x["interaction"], x["joint"]-x["content"]-x["intensity"])
                for a, b in (("content", "intensity"), ("intensity", "content")):
                    self.close(x[a+"_net"], x[a]-x["fee"])
                    self.close(x["shapley_"+a], (x[a]+x["joint"]-x[b])/2)
                self.close(x["shapley_content"]+x["shapley_intensity"], x["gain"]+x["fee"])

    def test_expected_and_ranked_use_same_quota_and_single_fee(self):
        noise = self.c["randomization"]
        self.close(noise["corrupt_rate"]["sd"], noise["genuine_rate"]["sd"])
        for name in ("ranked", "uniform"):
            p = self.c["policies"][name]
            h = p["horizon"]
            checks = dict(gain=h["gain"], hurt_rate=h["hurt"]/self.n,
                          genuine_rate=p["genuine"]/self.n, corrupt_rate=p["corrupt"]/self.n,
                          joint_vs_content=h["gain"]-h["content_net"],
                          joint_vs_intensity=h["gain"]-h["intensity_net"])
            for k, actual in checks.items():
                z = noise[k]
                self.close(z["expected"]+(z["ranked_minus_expected"] if name == "ranked" else 0), actual)
            x = self.direction["panels"]["all"][name]
            self.close(x["hurt"], p["first"]["hurt"]+x["new_hurt"]-x["avoided_hurt"])
            self.close(x["prefix"]+x["suffix"], h["gain"])
            self.close(x["hurt"], h["hurt"])

    def test_severity_and_direction_accounting(self):
        for b, group in self.severity["panels"].items():
            d = self.direction["panels"][b]
            for name, row in group.items():
                self.close(row["coverage"], row["accepted"]/d["n"])
                self.close(row["gain"], row["genuine_gain"]+row["corrupt_gain"])
                self.close(row["gain"], row["positive"]-row["burden"])
                if row["hurt"]:
                    self.close(row["severity"]*row["hurt"]/d["n"], row["burden"])
                if b == "all" and name in self.c["policies"]:
                    self.close(row["fixed_w"], self.c["diagnostics"]["fixed_stored_w"][name])
                    self.close(row["gain"], self.c["policies"][name]["horizon"]["gain"])
            self.close(group["calibrated"]["accepted"], d["slots"])
            self.close(group["abstain"]["accepted"], group["matched_uniform"]["accepted"])
            self.assertLessEqual(group["abstain"]["accepted"], d["slots"])
            for k in ("gain", "hurt", "burden"):
                self.close(d["fixed_true"][k]+d["fixed_false"][k], group["ranked"][k])
                parts = d["decomposition"][k]
                self.close(parts["volume"]+parts["strata"], d["uniform"][k])
                self.close(parts["direction_mix"]+parts["within_direction"],
                           group["ranked"][k]-group["uniform"][k])
            for k in ("hurt", "gross_hurt"):
                floor = d["hindsight_min_"+k]
                self.assertTrue(0 <= floor["unrestricted"] <= floor["truth_first"] <= d["truth_first"][k])
                self.assertLessEqual(floor["unrestricted"], d["ranked"][k])

    def test_pairs_are_new_directions_with_original_tickets(self):
        p = self.direction["paired"]
        n = p["draws"]
        self.assertEqual((p["seed"], n, p["probability_true"]), (48006, 256, .75))
        self.assertEqual([p["original"], p["tickets"]], self.results["seeds"][1:])
        self.assertEqual(self.direction["seeds"], self.severity["original_seeds"])
        self.assertTrue(set(self.severity["pilot_seeds"]).isdisjoint(self.results["seeds"]+[p["seed"]]))
        self.assertTrue(p["crossed_loss_reversal_exact"])
        self.assertLessEqual(p["max_score_reversal_error"], 1e-13)
        for b, obj in p["panels"].items():
            m, d = obj["metrics"], self.direction["panels"][b]
            prob = obj["wins"]/n
            self.close(prob, obj["win_rate"])
            self.close(sqrt(prob*(1-prob)/(n-1)), obj["win_mcse"])
            self.close(m["gap"]["original"], d["ranked"]["gain"]-d["uniform"]["gain"])
            for col in ("mean", "original"):
                self.close(m["gap"][col], m["ranked"][col]-m["uniform"][col])
                self.close(m["gap"][col], m["direction_mix"][col]+m["within_direction"][col])
            self.assertTrue(0 < m["changed_slots"]["mean"] <= d["slots"])
            self.assertEqual(obj["fewer_hurt_higher_burden"], n)
            self.assertLess(m["hurt_gap"]["q05_50_95"][-1], 0)
            self.assertGreater(m["burden_gap"]["q05_50_95"][0], 0)
        pooled = p["panels"]["all"]["metrics"]
        for key in ("ranked", "uniform", "gap", "burden_gap", "direction_mix", "within_direction"):
            self.close(pooled[key]["mean"], fsum(self.arrival["flow"][b]*
                       p["panels"][b]["metrics"][key]["mean"] for b in "AB")/self.n)
        gap = pooled["gap"]
        self.assertEqual(gap["below_original"]+gap["equal_original"], 0)
        self.assertTrue(gap["original"] < gap["q05_50_95"][0] < 0 < gap["q05_50_95"][-1])
        self.assertLess(abs(gap["mean"]), gap["mcse"])
        self.close(gap["original"], self.c["randomization"]["gain"]["ranked_minus_expected"])
        self.assertGreater(self.c["randomization"]["gain"]["sd"], gap["mcse"])

    def test_paired_tail_floor_cannot_certify_a_win(self):
        risk, hull = self.results["risk"], self.hull
        self.assertEqual(hull["lock"], self.results["lock"])
        self.assertTrue(hull["hindsight_only"] and hull["exploratory"] and not hull["tuning"])
        self.assertEqual((risk["candidate"], risk["release_gate"]), ("switch", "BLOCKED"))
        self.close(risk["tail_mass_people"], .05*self.n)
        controls = set(self.results["joint"])
        self.assertEqual(set(risk["passes"]), controls)
        locked = hull["hindsight"]["locked"]["paired_cvar95_floor"]
        for name in controls:
            contrast = risk["contrasts"][name]
            x = risk["policies"]
            self.close(contrast["delta_cvar95"]["estimate"], x["switch"]["cvar95"]-x[name]["cvar95"])
            tail = contrast["cvar95_harm"]
            self.assertLessEqual(locked[name], tail["estimate"]+1e-12)
            self.assertEqual(risk["passes"][name]["paired"], tail["bootstrap_simultaneous"][1] <= .01)
        for row in hull["hindsight"].values():
            floors = row["paired_cvar95_floor"]
            self.assertEqual(set(floors), controls)
            self.assertEqual(set(row["incompatible"]), {k for k in controls if floors[k] > .01+1e-12})
        h = hull["hindsight"]
        self.assertIn("window", h["plus_q"]["incompatible"])
        self.assertIn("q", h["plus_window"]["incompatible"])
        self.assertFalse(h["plus_q_window"]["incompatible"])
        self.assertFalse(self.results["all_numeric_checks"])
