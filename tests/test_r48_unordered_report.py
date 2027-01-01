"""R48 unordered replay, checked only from the published aggregate receipts."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import unittest


ROOT = Path(__file__).resolve().parents[1] / "research" / "round48"
NEW = ("unordered", "unordered_fixed", "unordered_static")
ARMS = NEW + ("switch", "person48", "tuned", "step90", "equal", "fixed90", "q", "window", "adaptive")


class UnorderedReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.bill, cls.ties, cls.old, cls.base = (
            json.loads((ROOT / (name + ".json")).read_bytes())
            for name in ("unordered", "unordered_budget", "ties", "budget", "results"))

    def test_reused_accounts_are_not_new_observations(self):
        for report in (self.report, self.bill, self.ties, self.old, self.base):
            self.assertEqual((report["status"], report["release"]), ("PARTIAL", "BLOCKED"))
        self.assertTrue(self.report["reused_panel"] and self.report["reverse_day_equal"])
        self.assertTrue(self.report["exploratory"] and self.bill["exploratory"])
        self.assertEqual(self.report["amendment"], "5351ed5782fa923cc8c36c5ed01cc4b4c902081d")
        risk, v = self.base["risk"], self.bill["validation"]
        self.assertEqual(risk["candidate"], "switch")
        self.assertTrue(set(NEW).isdisjoint(risk["policies"]))
        n = sum(self.ties["counts"][b] for b in "AB")
        self.assertEqual(n, self.ties["original_rows_matched"])
        self.assertEqual(n, risk["people"])
        self.assertEqual(n, sum(self.report["coefficients"].values()))
        for k, size in (("accounts", n), ("targets", self.base["validation"]["audited"])):
            self.assertEqual((self.report[k], v[k]), (size, size))
        for k in ("days", "targets"):
            self.assertEqual(v[k], self.ties["counts"][k])
        for name in NEW:
            self.assertEqual(self.report["counts"][name]["targets"], v["targets"])
        self.assertEqual(self.report["counts"]["unordered_fixed"]["different_fixed"], 0)
        self.assertEqual(v["receipt"], sha256((ROOT / "budget.json").read_bytes().replace(
            b"\r\n", b"\n")).hexdigest())
        self.assertEqual(self.bill["protocol"], self.base["lock"])
        self.assertEqual(v["model"], self.old["model"])
        self.assertEqual(self.report["scores"], self.bill["scores"])
        self.assertEqual(set(self.report["scores"]), set(ARMS))
        for source in (self.report, self.old):
            self.assertEqual(v["scores"], {k: source["scores"][k] for k in ARMS[3:]})

    def test_losses_crossings_and_tail_differences(self):
        sides = self.base["risk"]["sides"]
        rows = self.report["risk"]
        n, x = self.report["accounts"], rows["unordered"]
        self.assertEqual(set(rows), set(ARMS))
        tail = self.base["risk"]["policies"]["switch"]["cvar95"] + rows["switch"]["marginal_tail_delta"]
        for name, r in rows.items():
            self.assertAlmostEqual(sum(sides[b]["n"]*r[b] for b in "AB")/n, r["mean"], 13)
            if name not in NEW:
                for b in "AB":
                    self.assertAlmostEqual(r[b], sides[b]["mean"][name], 13)
                self.assertEqual(r["above_prior"], sum(sides[b]["affected"][name] for b in "AB"))
                self.assertAlmostEqual(tail - self.base["risk"]["policies"][name]["cvar95"],
                                       r["marginal_tail_delta"], 13)
            if name in self.ties["results"]["original"]:
                self.assertEqual(r["above_prior"], self.ties["results"]["original"][name]["harmed"])
            self.assertAlmostEqual(r["delta_mean"], x["mean"] - r["mean"], 13)
            self.assertEqual(r["new"] - r["spared"], x["above_prior"] - r["above_prior"])
            self.assertAlmostEqual(r["crossing_delta"], (r["new"] - r["spared"])/n, 13)
            self.assertTrue(0 <= r["new"] <= r["worse"] and 0 <= r["spared"] <= r["better"])
            self.assertLessEqual(r["better"] + r["worse"], n)
            self.assertGreaterEqual(r["paired_tail"] + 1e-12, max(r["delta_mean"], r["marginal_tail_delta"]))
            passed = (all(x[b] < r[b] for b in "AB") and x["above_prior"] < r["above_prior"]
                      and r["paired_tail"] <= .01 and r["marginal_tail_delta"] <= .001)
            self.assertEqual(r["joint_point"], passed)
        for name, pair in (("switch", (34, 39)), ("unordered_fixed", (9, 21))):
            self.assertEqual((rows[name]["spared"], rows[name]["new"]), pair)

    def _affordable(self, ledger):
        """Reprice one complete batch. Never take minima across adapters."""
        affordable = set(ARMS[1:])
        for p in ("serve", "full"):
            phase = ledger[p]
            self.assertEqual(set(phase["arms"]), set(ARMS))
            self.assertTrue(phase["within_caps"])
            self.assertEqual(phase["lifecycle"], "BLOCKED")
            self.assertEqual(phase["caps"], self.old[p]["caps"])
            cpu, bills = {}, {}
            for j, k in enumerate(ARMS):
                runs = phase["arms"][k]["runs"]
                self.assertEqual([(r["trial"], r["position"]) for r in runs],
                                 [(i, (j-4*i) % len(ARMS)) for i in range(3)])
                cpu[k] = median(r["cpu_ns"] for r in runs)
                bills[k] = []
                for r in runs:
                    self.assertTrue(r["complete"] and not r["violations"])
                    self.assertEqual(r["persisted_bytes"], ledger["validation"]["persisted_bytes"][k])
                    self.assertTrue(all(0 < r[a] <= limit for a, limit in phase["caps"].items()))
                    units = r["elapsed_ns"]/1e9*(1 + r["peak_rss_bytes"]/2**30) + r["write_bytes"]/2**30
                    self.assertAlmostEqual(units, r["units"], 12)
                    bills[k].append(units)
            passed = {k: cpu["unordered"] <= cpu[k] and all(a <= b for a, b in
                      zip(bills["unordered"], bills[k], strict=True)) for k in ARMS[1:]}
            self.assertEqual(passed, phase["paired_cost_pass"])
            self.assertEqual(phase["strict_cost"], all(passed.values()))
            affordable.intersection_update(k for k, ok in passed.items() if ok)
        return affordable

    def test_six_bills_and_point_screen_do_not_establish_a_win(self):
        affordable = self._affordable(self.bill)
        self.assertEqual(self.report["cost_pass"], {k: k in affordable for k in ARMS[1:]})
        screened = [k for k in ARMS[1:] if self.report["risk"][k]["joint_point"] and k in affordable]
        self.assertEqual(self.report["screening_only"], screened)
        self.assertEqual(screened, ["person48"])
        self.assertIn("switch", affordable)
        self.assertNotIn("unordered_fixed", affordable)

    def test_common_adapter_preserves_scores_but_removes_the_only_screened_match(self):
        common = json.loads((ROOT / "unordered_common.json").read_bytes())
        raw = (ROOT / "unordered_budget.json").read_bytes().replace(b"\r\n", b"\n")
        receipt = sha256(raw).hexdigest()
        self.assertEqual(receipt, "989528ef7481c73dea57ad6a02767bfe1de3fa22ceba8c8f9ac95b16eaeea98b")
        self.assertEqual(common["validation"], dict(self.bill["validation"],
                         adapter="common_day_topic_v1", native_receipt=receipt))
        for k in ("protocol", "status", "release", "exploratory", "scores"):
            self.assertEqual(common[k], self.bill[k])
        affordable = self._affordable(common)
        self.assertEqual(affordable, {"adaptive", "equal", "fixed90"})
        points = {k for k in ARMS[1:] if self.report["risk"][k]["joint_point"]}
        self.assertEqual(points, {"person48"})
        self.assertTrue(affordable.isdisjoint(points))
        self.assertEqual(set(self.report["screening_only"]), points)
