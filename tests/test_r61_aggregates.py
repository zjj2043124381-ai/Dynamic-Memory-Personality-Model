"""Independent R61 checks on public aggregates. No private packets or fitted weights."""
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import median
import unittest


ROOT = Path(__file__).resolve().parents[1] / "research" / "round61"
ARMS = ("adaptive", "base", "first_stop", "logit", "window", "ema", "equal", "dynamic_q")
FEE = .000030


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


class PublicAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r, cls.s, cls.b, cls.noise = map(read, ("results", "safety", "budget", "noise"))
        cls.panels = cls.r["panels"]
        cls.domains = cls.s["domains"]

    def close(self, x, y):
        self.assertAlmostEqual(x, y, delta=1e-12)

    def test_people_and_subject_weighting(self):
        for artifact in (self.r, self.s, self.b, self.noise, *self.domains.values()):
            self.assertEqual((artifact["status"], artifact["release"]), ("PARTIAL", "BLOCKED"))
        sizes = self.r["people"]
        self.assertEqual(sizes, dict(J=302, M=221, R=186))
        self.assertEqual(self.r["reached"], {key: n//4 for key, n in sizes.items()})
        self.assertEqual(self.b["test"]["counts"], dict(subjects=sizes, scored=709, forecasts=4558))
        p = self.panels["pisa"]
        parts = [self.panels[key] for key in ("M", "R")]
        self.assertEqual(p["people"], sum(x["people"] for x in parts))
        for key, count in p["counts"].items():
            self.assertEqual(count, sum(x["counts"].get(key, 0) for x in parts))
        for arm in p["arms"]:
            for kind in ("raw", "charged"):
                mean = sum(x["arms"][arm][kind]["mean"]*x["people"] for x in parts)/p["people"]
                self.close(p["arms"][arm][kind]["mean"], mean)
        # M and R contribute disjoint people but some schools are in both.
        self.assertLess(p["schools"], sum(x["schools"] for x in parts))
        self.assertEqual(self.panels["cold"]["people"], p["people"])
        self.assertEqual(sum(self.panels[tag]["people"] for tag in self.domains), 709)

    def test_fixed_slots_fees_and_direction_symmetry(self):
        for tag, horizon in (("M", 10), ("R", 11), ("jsp", 1), ("cold", 2)):
            row = self.panels[tag]
            c, arms = row["counts"], row["arms"]
            self.assertEqual(c["forecasts"], row["people"]*horizon)
            self.assertEqual(c["up"]+c["down"], c["first"]+c.get("recover", 0))
            self.assertEqual(c["outside"], (row["people"]-c["reached"])*horizon)
            self.assertEqual(c["reached"], c["first"])
            for k in ("adaptive", "inverse", "fair", "first_stop"):
                moves = c["first"]+(c.get("recover", 0) if k != "first_stop" else 0)
                self.close(arms[k]["charged"]["mean"]-arms[k]["raw"]["mean"],
                           FEE*moves/c["forecasts"])
            for kind in ("raw", "charged"):
                self.close(arms["fair"][kind]["mean"],
                           (arms["adaptive"][kind]["mean"]+arms["inverse"][kind]["mean"])/2)
            # The two signs have the same initial action. Fair recovery costs
            # d^2 plus its fee on every additional slot, independent of y.
            self.close(arms["fair"]["charged"]["mean"]-arms["first_stop"]["charged"]["mean"],
                       (FEE+.00045**2)*c.get("recover", 0)/c["forecasts"])

    def test_action_and_person_denominators(self):
        for key, groups in self.r["actions"].items():
            p = self.panels[key]
            for tag in ("first", "recover"):
                if tag not in groups:
                    self.assertEqual(p["counts"].get(tag, 0), 0)
                    continue
                total = groups[tag]
                parts = [v for k, v in groups.items() if k.startswith(tag+"_")]
                self.assertEqual(total["n"], p["counts"][tag])
                self.assertEqual(total["harmed"], sum(v["harmed"] for v in parts))
                self.assertEqual(total["n"], sum(v["n"] for v in parts))
                self.close(total["actual_harm"], total["harmed"]/total["n"])
                for field in ("expected_gain", "actual_gain", "expected_harm", "actual_harm"):
                    self.close(total[field], sum(v["n"]*v[field] for v in parts)/total["n"])
        # Undo the equal-person weighting inside each fixed-length subject.
        loss = sum(self.panels[k]["counts"]["forecasts"] *
                   self.panels[k]["harm"]["first_stop"]["gap"] for k in ("M", "R"))
        recovery = self.r["actions"]["pisa"]["recover"]
        self.close(-loss/recovery["n"], recovery["actual_gain"])
        moved = self.domains["pisa"]["panels"]["moved"]["risks"]
        a, f, d = (moved[k] for k in ("adaptive_minus_base", "first_stop_minus_base",
                                      "adaptive_minus_first_stop"))
        self.assertEqual((f["harmed"], a["harmed"]), (50, 54))
        self.assertEqual((d["helped"], d["harmed"], d["tied"]), (50, 41, 10))
        self.assertEqual((recovery["n"], recovery["harmed"]), (149, 50))
        self.assertGreater(a["paired_cvar05"], f["paired_cvar05"])
        self.assertGreater(a["maximum"], f["maximum"])
        self.assertGreater(d["gap"], 0)

    def test_crosscheck_two_independent_risk_summaries(self):
        for tag, report in self.domains.items():
            p, audit = self.panels[tag], report["panels"]
            full = audit["all"]
            self.assertEqual((full["people"], full["forecasts"], full["reached"]),
                             (p["people"], p["counts"]["forecasts"], p["counts"]["reached"]))
            for k, comp in full["risks"].items():
                arm, ref = k.split("_minus_")
                d = p["arms"][ref]["adaptive_minus"] if arm == "adaptive" else p["arms"][arm]["vs_base"]
                self.close(comp["gap"], d["gap"])
                self.close(comp["maximum"], d["paired"]["maximum"])
                self.close(comp["paired_cvar05"], d["paired"]["cvar05"])
                self.close(comp["harm_rate"], d["harmed"]/full["people"])
                for field in ("helped", "harmed", "tied"):
                    self.assertEqual(comp[field], d[field])
                    self.assertEqual(comp[field], sum(audit[g]["risks"][k][field]
                                                       for g in ("moved", "unmoved")))
                self.assertEqual(sum(comp[h] for h in ("harmed", "helped", "tied")), full["people"])
                if arm == "adaptive":
                    for g in ("moved", "unmoved"):
                        match = p["matched"][g]["adaptive_minus"][ref]
                        self.close(audit[g]["risks"][k]["gap"], match["gap"])
                        self.assertEqual(audit[g]["risks"][k]["harmed"], match["harmed"])
            for g in ("all", "moved", "unmoved"):
                x = audit[g]
                a, f = (x["risks"][k+"_minus_base"] for k in ("adaptive", "first_stop"))
                both = a["harm_rate"] < f["harm_rate"] and a["paired_cvar05"] < f["paired_cvar05"]
                self.assertEqual(x["both_improve"], both)
                self.assertEqual(x["protection"], both and a["maximum"] <= f["maximum"])
            self.assertEqual(p["protection"], report["protection"])
            self.assertEqual(p["protection"], full["protection"] and audit["moved"]["protection"])

    def test_two_step_boundary_no_recovery_no_win(self):
        for tag in ("cold", "jsp"):
            p = self.panels[tag]
            self.assertEqual(p["counts"].get("recover", 0), 0)
            self.assertEqual(p["harm"]["first_stop"]["tied"], p["people"])
            self.assertEqual(p["arms"]["adaptive"]["charged"], p["arms"]["first_stop"]["charged"])
            self.assertFalse(p["coverage"])
        # The descriptive PISA prefix is not another group of short careers.
        self.assertEqual(self.domains["pisa"]["panels"]["short"]["people"], 0)
        jsp = self.domains["jsp"]["panels"]
        self.assertEqual(jsp["all"], jsp["short"])
        self.assertFalse(jsp["short"]["protection"])
        tie = self.panels["jsp"]["gates"]["first_stop"]["bounds"]
        for key in ("mean", "tail", "paired", "incidence"):
            self.assertEqual(tie[key], dict(estimate=0., upper=1.))

    def test_nonrevolving_and_absolute_prefix_invariants(self):
        for tag, report in self.domains.items():
            all_rows = report["panels"]["all"]
            self.assertEqual((report["cap"], report["positive_cap"]), (.008, .0035))
            for k, ledger in all_rows["incremental"].items():
                self.assertFalse(any(ledger["tight_breaches"].values()))
                self.assertFalse(any(ledger["breaches"].values()))
                m = ledger["maxima"]
                self.assertLessEqual(m["peak"], m["signed_reserve"]+1e-12)
                self.assertLessEqual(m["positive"], m["positive_reserve"]+1e-12)
                self.assertLessEqual(m["signed_reserve"], m["positive_reserve"]+1e-12)
                self.assertLessEqual(m["positive_reserve"], .0035+1e-12)
            q = self.panels[tag]["prefix_safety"]
            for k, row in all_rows["absolute"].items():
                expected = q["breached_any"] if k == "either" else q["by_anchor"][k]
                self.assertEqual(row["adaptive"], expected)
                for ref in ("vs_base", "vs_first_stop"):
                    d = row[ref]
                    self.assertEqual(d["original"], d["retained"] + d["prevented"])
                    self.assertEqual(row["adaptive"], d["retained"] + d["new"])
            self.assertEqual(q["by_anchor"]["logit"]+q["by_anchor"]["window"],
                             q["breached_any"]+q["breached_multiple"])
            self.assertFalse(self.panels[tag]["safety"])
        change = self.domains["pisa"]["panels"]["all"]["absolute"]["either"]["vs_first_stop"]
        self.assertEqual((change["new"], change["prevented"]), (1, 1))

    def test_reprice_48_rotated_receipts(self):
        caps = dict(elapsed_ns=120_000_000_000, peak_rss_bytes=512 << 20, write_bytes=64 << 20)
        for phase in ("serve", "full"):
            ledger = self.b[phase]
            self.assertEqual(ledger["caps"], caps)
            self.assertEqual(set(ledger["arms"]), set(ARMS))
            prices, cpu = {}, {}
            for i, arm in enumerate(ARMS):
                item = ledger["arms"][arm]
                runs = item["runs"]
                self.assertEqual(len(runs), 3)
                prices[arm] = []
                for j, row in enumerate(runs):
                    self.assertEqual((row["trial"], row["position"]), (j, (i-4*j)%8))
                    self.assertTrue(row["complete"])
                    self.assertFalse(row["violations"])
                    for k, bound in caps.items():
                        self.assertTrue(0 < row[k] <= bound)
                    self.assertTrue(0 <= row["fit_ns"] <= row["cpu_ns"])
                    value = Fraction(row["elapsed_ns"]*((1 << 30)+row["peak_rss_bytes"])
                                     +row["write_bytes"]*10**9, 10**9 << 30)
                    self.assertLessEqual(abs(float(value)-row["units"]), 2*math.ulp(row["units"]))
                    prices[arm].append(value)
                cpu[arm] = median(r["cpu_ns"] for r in runs)
                self.assertEqual(cpu[arm], item["median_cpu_ns"])
                self.close(float(median(prices[arm])), item["median_units"])
            passed = {k: cpu["adaptive"] <= cpu[k] and all(x <= y for x, y in
                      zip(prices["adaptive"], prices[k], strict=True)) for k in ARMS[1:]}
            self.assertEqual(ledger["paired_cost_pass"], passed)
            self.assertTrue(ledger["within_caps"])
            self.assertEqual(ledger["strict_cost"], all(passed.values()))
            self.assertEqual([k for k in passed if passed[k]], ["dynamic_q"])

    def test_fourteen_registered_comparisons(self):
        for tag, seed in (("pisa", 61001), ("jsp", 61002)):
            p = self.panels[tag]
            self.assertEqual(p["seed"], seed)
            self.assertEqual(set(p["gates"]), set(ARMS[1:]))
            c = p["counts"]
            self.assertEqual(p["coverage"], min(c["up"], c["down"]) > 0 and
                             c["reached"]*20 >= p["people"])
            for arm, g in p["gates"].items():
                b = g["bounds"]
                a, v = p["arms"]["adaptive"], p["arms"][arm]
                d = v["adaptive_minus"]
                self.close(b["mean"]["estimate"], d["gap"])
                self.close(b["tail"]["estimate"], a["charged"]["cvar05"]-v["charged"]["cvar05"])
                self.close(b["paired"]["estimate"], d["paired"]["cvar05"])
                self.close(b["incidence"]["estimate"], d["harmed"]/p["people"])
                checks = dict(raw=a["raw"]["mean"] < v["raw"]["mean"],
                              mean=b["mean"]["upper"] < 0, tail=b["tail"]["upper"] <= .001,
                              paired=b["paired"]["upper"] <= .01, incidence=b["incidence"]["upper"] < .5,
                              maximum=a["charged"]["maximum"] <= v["charged"]["maximum"],
                              parity=max(b["bank_means"].values()) < 0, deletion=d["worst_deletion"] < 0)
                self.assertEqual(g["checks"], checks)
                self.assertEqual(g["prediction"], all(checks.values()))
                paid = all(self.b[phase]["paired_cost_pass"][arm] for phase in ("serve", "full"))
                self.assertEqual(g["process"], paid)
                self.assertEqual(g["joint"], all(checks.values()) and paid and p["safety"]
                                 and p["coverage"] and p["protection"])
                self.assertFalse(g["joint"])
