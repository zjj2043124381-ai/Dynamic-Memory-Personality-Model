"""Release guardrails for R57. These aggregate checks require no pupil records."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase

from research.round57 import verify
from dmpm import forward_memory as m


def load(file):
    return json.loads((verify.HERE/file).read_bytes())


class Release(TestCase):
    def test_frozen_inputs_and_bills(self):
        verify.sources()
        for path, digest in (("budget.json",verify.BILL),("compact_budget.json",verify.COMPACT)):
            blob = (verify.HERE/path).read_bytes()
            self.assertEqual(sha256(blob).hexdigest(), digest)
            receipt = json.loads(blob)
            self.assertEqual(receipt["lock"], verify.cost.REG)
            self.assertEqual(receipt["release"], "BLOCKED")
            self.assertEqual(receipt["test"]["counts"]["scored"], 3613)
            for phase in ("serve", "full"):
                for arm in receipt[phase]["arms"].values():
                    self.assertEqual(len(arm["runs"]), 3)
        self.assertEqual(load("budget.json")["scores"]["forward"],
                         load("compact_budget.json")["scores"]["compact"])

    def test_up_only_is_fitted_not_an_invariant(self):
        table = load("lock.json")["models"]["1"]["table"]
        summary = verify.collapse(table)
        self.assertEqual(summary, load("analysis.json")["direction"])
        self.assertTrue(summary["upward_only_after_prescreen"])
        for key in ("dir-1", "dir1", next(k for k in table if k.isdigit())):
            alt = deepcopy(table)
            down = key == "dir-1" or (key.isdigit() and int(key)<1000)
            alt[key] = [[.01 if down else 0., 0., 0.]]*2
            self.assertFalse(verify.collapse(alt)["upward_only_after_prescreen"])

    def test_public_status_and_denominators(self):
        report, detail = load("results.json"), load("analysis.json")
        verify.consistent(report, detail)
        for obj in (report, detail):
            self.assertEqual((obj["status"], obj["release"]), ("PARTIAL", "BLOCKED"))
        for group, n in (("all",140890),("short",28904)):
            panel = report["profiles"][group]
            self.assertEqual(panel["counts"]["forecasts"], n)
            self.assertEqual(panel["counts"]["cold"], 2*panel["people"])
            self.assertEqual(set(panel["references"]), set(m.ARMS[1:]))
            self.assertFalse(any(c["joint_pass"] for c in panel["references"].values()))
            self.assertFalse(panel["coverage_pass"])
            self.assertLessEqual(report["account"]["reservations_high"], m.LIMIT+m.EPS)
            alt = detail["reanchor"]["panels"][group]["forward"]
            self.assertEqual(alt["harmed"], alt["recipient_harmed"]+alt["probe_only"])
            self.assertEqual(alt["harmed"], alt["raw_harmed"]+alt["fee_flip"])
            self.assertAlmostEqual(alt["gain"],alt["raw_gain"]-alt["fee"])

    def test_reject_cross_report_drift(self):
        r, a = load("results.json"), load("analysis.json")
        for path in (("lockout","groups","all","counts","harmed_capped"),
                     ("restart","all","harmed_before"),("ceiling","short","window"),
                     ("reanchor","panels","all","forward","max_reserved")):
            bad = deepcopy(a)
            target = bad
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] += 1
            with self.assertRaises(ValueError):
                verify.consistent(r,bad)

    def test_prefix_and_final_harm_are_separate(self):
        a = load("analysis.json")
        capped = a["lockout"]["groups"]["all"]
        self.assertLess(capped["capped_peak"]["maximum"],capped["uncapped_peak"]["maximum"])
        counts = capped["counts"]
        self.assertEqual(counts["harmed_capped"],counts["harmed_uncapped"]
                         +counts["newly_harmed"]-counts["spared"])
        z = a["restart"]["all"]
        self.assertLess(z["harmed_after"],z["harmed_before"])
        self.assertGreater(z["peak"]["cvar05"],z["original_peak"]["cvar05"])
        self.assertAlmostEqual(z["net_delta"]["mean"], z["first_delta"]+z["later_delta"])
