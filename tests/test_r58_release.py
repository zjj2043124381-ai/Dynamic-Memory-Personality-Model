"""Shipping-level regression checks on released aggregates only."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

from dmpm import recoverable as m
from research.round58 import cost, verify


def obj(name):
    return json.loads((cost.HERE/name).read_bytes())


class Release(unittest.TestCase):
    def test_executable_and_process_evidence(self):
        verify.sources()
        for name, digest, size in (("budget.json",verify.BILL,7),("lean_budget.json",verify.LEAN,5)):
            raw = (cost.HERE/name).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(),digest)
            b = json.loads(raw)
            self.assertEqual(b["lock"],cost.REG)
            self.assertEqual(b["release"],"BLOCKED")
            for stage in ("serve","full"):
                self.assertEqual(len(b[stage]["arms"]),size)
                for a in b[stage]["arms"].values():
                    self.assertEqual(len(a["runs"]),3)
        self.assertEqual(obj("budget.json")["scores"]["adaptive"],
                         obj("lean_budget.json")["scores"]["lean"])

    def test_consistency(self):
        a,b = obj("results.json"),obj("analysis.json")
        verify.consistent(a,b)
        for x in (a,b,obj("synthetic.json")):
            self.assertEqual((x["status"],x["release"]),("PARTIAL","BLOCKED"))
        for k,people,teams,n in (("all",1974,144,44926),("short",364,132,1608)):
            panel = a["panels"][k]
            self.assertEqual((panel["people"],panel["teams"],panel["counts"]["forecasts"]),
                             (people,teams,n))
            self.assertEqual(set(panel["gates"]),set(m.ARMS[1:]))
            self.assertFalse(any(t["joint"] for t in panel["gates"].values()))
            self.assertTrue(panel["coverage"])
            self.assertLessEqual(panel["max_reserve"],m.LIMIT+m.EPS)
            c = b["recovery"][k]["adaptive"]["counts"]
            self.assertEqual(c["paid_still"]+c["starts"],c["queries"])

    def test_fail_closed(self):
        a,b = obj("results.json"),obj("analysis.json")
        for path in (("matched","short","blocks"),("attainable","all","loss","logit"),
                     ("recovery","short","adaptive","counts","queries"),
                     ("patience","all","adaptive","harmed")):
            bad = deepcopy(b)
            child = bad
            for k in path[:-1]:
                child = child[k]
            child[path[-1]] += 1
            with self.assertRaises(ValueError):
                verify.consistent(a,bad)

    def test_true_short_distinct_from_prefix(self):
        p = obj("results.json")["panels"]
        self.assertEqual(p["short"]["people"]+p["long"]["people"],p["all"]["people"])
        self.assertLess(p["short"]["people"],p["first_eight"]["people"])
        self.assertLess(p["short"]["counts"]["cold"],2*p["short"]["people"])
        self.assertEqual(p["all"]["people"],p["first_eight"]["people"])
        self.assertEqual(obj("analysis.json")["patience"]["short"]["wait_eight"]["recipients"],0)

    def test_best_case_does_not_erase_paired_tail(self):
        a = obj("analysis.json")
        for name in ("all","short"):
            z = a["attainable"][name]
            for ref in ("logit","window"):
                comp = z["paired"][ref]
                self.assertGreater(comp["free_all"]["cvar05_gap"],.01)
                self.assertLessEqual(comp["free_all"]["cvar05_gap"],comp["adaptive"]["cvar05_gap"])
            self.assertLessEqual(z["loss"]["free_all"],z["loss"]["free_except_cold"])
            self.assertLessEqual(z["loss"]["local_oracle"],z["loss"]["adaptive"])

    def test_estimands_and_fees(self):
        a = obj("analysis.json")
        d = a["matched"]["all"]["branches"]["chosen"]["vs_exit"]
        self.assertGreater(d["gain_per_block"],0)
        self.assertLess(d["gain_per_recipient_block"],0)
        r = a["recovery"]["all"]["vs_eager"]
        self.assertLess(r["gap"]["mean"],0)
        self.assertGreater(r["gap_after_rebate"],0)
        self.assertAlmostEqual(r["gap"]["mean"]+r["terminal_rebate"],r["gap_after_rebate"])
