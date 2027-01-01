"""R48 FOLLOWUP receipts. Standard library, no replay of individual records."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[1]/"research"/"round48"
ARMS = ("consensus", "switch", "person48", "tuned", "step90", "equal", "fixed90",
        "q", "window", "adaptive")


def raw(name):
    return (ROOT/(name+".json")).read_bytes().replace(b"\r\n", b"\n")


class FollowupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.old, cls.new, cls.bill = (json.loads(raw(k)) for k in
            ("results", "budget", "consensus", "consensus_budget"))

    def test_amendment_reuses_baselines_without_replacing_primary(self):
        for report in (self.new, self.bill):
            self.assertEqual((report["status"], report["release"]), ("PARTIAL", "BLOCKED"))
            self.assertTrue(report["exploratory"])
        self.assertTrue(self.new["reused_panel"])
        self.assertEqual(self.new["amendment"], "e9e5e1a8ed4b300da3ff75f28c8459affe8192f3")
        self.assertEqual(sha256(raw("results")).hexdigest(),
                         "35ac52d2e21a4863bf9254ace709a31c2d594e676934cb9584e069fe8ee1a0d2")
        v = self.bill["validation"]
        self.assertEqual(v["receipt"], sha256(raw("budget")).hexdigest())
        self.assertEqual(v["model"], self.old["model"])
        self.assertEqual(self.base["lock"], self.bill["protocol"])
        self.assertEqual(v["scores"], {k: self.old["scores"][k] for k in ARMS[1:]})
        self.assertEqual(self.bill["scores"], {k: self.new["scores"][k] for k in ARMS})
        self.assertEqual(self.base["risk"]["candidate"], "switch")
        self.assertNotIn("consensus", self.base["joint"])

    def test_predictions_crossings_and_account_losses_are_distinct(self):
        n, steps = self.base["risk"]["people"], self.base["validation"]["audited"]
        self.assertEqual((self.new["accounts"], self.new["targets"]), (n, steps))
        counts = self.new["counts"]
        self.assertEqual(counts["consensus"]["different_switch"], 352693)
        self.assertEqual(counts["unprotected"]["outside"], 441604)
        for arm, stats in self.new["results"].items():
            self.assertEqual(counts[arm]["targets"], steps)
            self.assertEqual(counts[arm]["outside"] > 0, arm == "unprotected")
            self.assertEqual(stats["against"]["anchor"]["new"] > 0, arm == "unprotected")
            sides = self.base["risk"]["sides"]
            self.assertAlmostEqual(stats["mean"], sum(stats[b]*sides[b]["n"] for b in "AB")/n)
            for control, contrast in stats["against"].items():
                ref = self.base["risk"]["policies"][control]
                self.assertAlmostEqual(contrast["mean_delta"], stats["mean"]-ref["mean"])
                self.assertEqual(contrast["new"]-contrast["spared"], stats["affected"]-ref["affected"])
                self.assertLessEqual(contrast["better"]+contrast["worse"], n)
                # CVaR(X-Y) bounds CVaR(X)-CVaR(Y), not the reverse.
                self.assertGreaterEqual(contrast["tail_delta"]+1e-12, stats["tail"]-ref["cvar95"])
        c = self.new["results"]["consensus"]["against"]
        for k, expected in (("person48", (15, 9)), ("switch", (30, 34))):
            self.assertEqual((c[k]["spared"], c[k]["new"]), expected)

    def test_sixty_matched_processes_do_not_authorize_deployment(self):
        affordable = set(ARMS[1:])
        processes = 0
        for phase in ("serve", "full"):
            report = self.bill[phase]
            self.assertEqual(report["caps"], self.old[phase]["caps"])
            self.assertEqual(set(report["arms"]), set(ARMS))
            self.assertEqual(report["lifecycle"], "BLOCKED")
            cpu, prices = {}, {}
            for j, name in enumerate(ARMS):
                runs = report["arms"][name]["runs"]
                self.assertEqual([(r["trial"], r["position"]) for r in runs],
                                 [(i, (j-4*i) % len(ARMS)) for i in range(3)])
                cpu[name] = median(r["cpu_ns"] for r in runs)
                prices[name] = []
                for r in runs:
                    processes += 1
                    self.assertTrue(all(0 < r[k] <= cap for k, cap in report["caps"].items()))
                    price = r["elapsed_ns"]/1e9*(1+r["peak_rss_bytes"]/2**30)+r["write_bytes"]/2**30
                    self.assertAlmostEqual(price, r["units"], places=12)
                    prices[name].append(price)
            passed = {k: cpu["consensus"] <= cpu[k] and all(a <= b for a, b in
                      zip(prices["consensus"], prices[k], strict=True)) for k in ARMS[1:]}
            self.assertEqual(passed, report["paired_cost_pass"])
            self.assertEqual(report["strict_cost"], all(passed.values()))
            affordable.intersection_update(k for k, ok in passed.items() if ok)
        self.assertEqual(processes, 60)
        self.assertEqual(affordable, {k for k, ok in self.new["cost_pass"].items() if ok})
        c = self.new["results"]["consensus"]["against"]
        safe = {k for k in ARMS[1:] if c[k]["tail_delta"] <= .01}
        self.assertEqual(safe, {"person48", "switch"})
        self.assertTrue(affordable and affordable.isdisjoint(safe))
