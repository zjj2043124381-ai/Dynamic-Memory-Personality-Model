"""R52 release checks from public aggregates only, no data or runtime dependencies."""
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import fmean, median
import unittest


ROOT = Path(__file__).resolve().parents[1]/"research"/"round52"
PRIMARY = ("robust", "matched", "nominal", "transfer_gate", "plain", "transfer",
           "anchor", "global", "equal", "fixed90", "recent", "old", "decay2", "decay7", "ridge")
EXTRA = ("course_personal", "course", "peer", "shrink", "robust", "transfer",
         "transfer_gate", "ridge", "decay2", "decay7", "anchor")
PRICE, STEP = .000025, .005
BANK = {"BMU": "A", "UEF": "A", "SU": "B", "UL": "B"}


def load(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def packed(params):
    return json.dumps(params, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class PublishedR52(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock, cls.bill, cls.r, cls.x = map(load, ("lock", "budget", "results", "transition"))
        cls.n = cls.r["external"]["counts"]["scored"]
        cls.main = cls.r["methods"]

    def test_split_and_model_receipts(self):
        dev, test = self.lock["development"], self.r["external"]
        for record in (self.lock, self.r, self.x, self.bill, self.x["ledger"]):
            self.assertEqual((record["status"], record["release"]), ("PARTIAL", "BLOCKED"))
        for panel in (self.bill, self.x["ledger"]):
            self.assertEqual(panel["dev"], dev)
            self.assertEqual(panel["test"], test)
            self.assertEqual(panel["lock"], self.r["lock"])
        self.assertEqual((dev["stage"], test["stage"]), ("dev", "test"))
        self.assertNotEqual(dev["sha256"], test["sha256"])
        self.assertEqual(test["sha256"], "f7ca112e40eee9abcfbf36171fdc82bff879cb349ae28175f6775c86a141badc")
        self.assertEqual(dev["sha256"], "3475275e94f0b05c24c1df2913c5433341a2c1d2b713c033dd5c558c807f2022")
        for part, year in [("fit", "2017"), ("cal", "2018")]:
            size = sum(c["n"] for c in dev["courses"] if c["day0"].startswith(year))
            self.assertEqual(dev["counts"]["partitions"][part], size)
        self.assertLess(max(c["day0"] for c in dev["courses"]), min(c["day0"] for c in test["courses"]))
        for c, manifest in zip(self.r["classes"], test["courses"], strict=True):
            self.assertEqual({k: c[k] for k in manifest}, manifest)
            self.assertTrue(0 <= c["seats"] <= c["n"]//4)
        self.assertEqual(sum(c["seats"] for c in self.r["classes"]), self.main["robust"]["actions"])
        self.assertEqual(sum(c["n"] for c in test["courses"]), self.n)
        self.assertEqual({s: sum(c["n"] for c in test["courses"] if BANK[c["institution"]] == s)
                          for s in "AB"}, test["counts"]["partitions"])
        self.assertEqual(self.lock["models"]["1"]["scale"], 0.)
        for a, b in (("global", "anchor"), ("robust", "plain")):
            self.assertEqual(self.bill["scores"][a], self.bill["scores"][b])
        for k in set(PRIMARY) & set(EXTRA):
            for key in ("models", "scores"):
                self.assertEqual(self.bill[key][k], self.x["ledger"][key][k])
            for field in ("mean", "macro", "maximum", "tail", "charged", "actions"):
                self.assertEqual(self.main[k][field], self.x["metrics"][k][field])

    def test_locked_coefficients_match_each_worker(self):
        # The validation score lock uses the selected scale, except in both
        # transfer controls, which share the same prespecified unit shift.
        pair = ("old", "recent")
        global_keys = pair+("weight",)
        anchor = global_keys+("rate", "scale")
        fields = {name: (name,) for name in ("old", "recent", "decay2", "decay7", "ridge")}
        fields.update(equal=pair, fixed90=pair, anchor=anchor, transfer=global_keys+("rate",),
                      transfer_gate=global_keys+("rate", "transfer_residual"))
        fields["global"] = global_keys
        model = self.lock["models"]["1"]
        packets = set()
        for arm in PRIMARY:
            blob = packed({k:model[k] for k in fields.get(arm, anchor+("residual",))})
            self.assertEqual(sha256(blob).hexdigest(), self.bill["models"][arm])
            for row in self.bill["serve"]["arms"][arm]["runs"]:
                packets.add(row["payload_bytes"]-len(blob))
        self.assertEqual(len(packets), 1)
        self.assertGreater(min(packets), 0)
        self.assertEqual(len({row["payload_bytes"] for arm in self.bill["full"]["arms"].values()
                              for row in arm["runs"]}), 1)
        for a in ("course", "course_personal", "peer"):
            self.assertEqual(self.x["ledger"]["models"][a], sha256(packed({})).hexdigest())

    def test_action_value_direction_and_local_reference(self):
        for name, ref in [("robust", "anchor"), ("nominal", "anchor"), ("transfer_gate", "transfer")]:
            a, base = self.main[name], self.main[ref]
            x = self.r["exposure"][name]
            g = x["groups"]
            self.assertLessEqual(x["maximum_weight_change"], .1+1e-14)
            self.assertEqual(g["keep"]["n"], self.n-a["actions"])
            self.assertEqual(g["keep"]["net"], 0.)
            for keys in (("strengthen", "weaken"), ("up", "down")):
                self.assertEqual(sum(g[k]["n"] for k in keys), a["actions"])
                value = fsum(g[k]["net"]*g[k]["n"] for k in keys)/self.n
                self.assertAlmostEqual(base["mean"]-a["charged"], value, places=13)
                for k in keys:
                    v = g[k]
                    self.assertAlmostEqual(v["error_rate"]*v["n"], v["errors"])
                    self.assertGreater(v["lower_net"], 0.)
                    self.assertAlmostEqual(v["expected_net"], v["expected_gain"]-v["expected_harm"]-PRICE)
                    self.assertAlmostEqual(v["net"], v["gain"]-v["harm"]-PRICE)
                    self.assertAlmostEqual(v["expected_net"]-v["net"],
                                           2*STEP*(v["error_rate"]-v["expected_error_rate"]))
            if x["reversal_actions"] == a["actions"]:
                # Sum the two opposite losses before taking any tail statistic.
                self.assertAlmostEqual(x["reversal_charged"]+a["charged"]-2*base["mean"],
                                       2*(STEP**2+PRICE)*a["actions"]/self.n, places=13)
        # Independent reconstruction on the frozen panel, aggregated margins only.
        g = self.r["exposure"]["robust"]["groups"]
        for key, n, wrong in (("strengthen", 18, 7), ("weaken", 32, 20),
                              ("up", 27, 10), ("down", 23, 17)):
            self.assertEqual((g[key]["n"], g[key]["errors"]), (n, wrong))
        for key in ("robust", "nominal", "plain", "matched"):
            self.assertEqual(self.main[key]["worse"]+self.main[key]["better"], self.main[key]["actions"])
        self.assertLess(g["weaken"]["net"], 0.)
        self.assertGreater(g["up"]["net"], 0.)

    def test_uniform_and_tail_limits(self):
        r = self.main["robust"]
        self.assertEqual(r["actions"], self.main["matched"]["actions"])
        # Independent 23-stratum permutation mean from the released packet replay.
        self.assertAlmostEqual(self.r["uniform_mean"], .29161028162591474, places=13)
        self.assertLess(self.r["uniform_mean"], r["mean"])
        self.assertLess(r["mean"], self.main["matched"]["mean"])
        self.assertLess(r["mean"], self.main["anchor"]["mean"])
        self.assertGreater(r["charged"], self.main["anchor"]["charged"])
        for key in ("robust", "matched", "nominal", "plain"):
            a = self.main[key]
            self.assertLessEqual(a["paired"], a["largest_increase"]+1e-14)
            self.assertLess(a["largest_increase"], .008-1e-14)
        # The structural action bound holds against its own anchor. The bootstrap
        # upper bound against a comparator need not inherit this cap.
        v = self.r["contrasts"]["robust-anchor"]
        self.assertAlmostEqual(v["paired"]["estimate"], r["paired"])
        self.assertAlmostEqual(v["incidence"]["estimate"], r["worse"]/self.n)

    def test_course_weighting_omit_school_and_joint_gate(self):
        courses = self.r["classes"]
        for first, scores, contrasts, means in [
            ("robust", self.main, self.r["contrasts"],
             {a: [r["means"][a] for r in courses] for a in PRIMARY}),
            ("course_personal", self.x["metrics"], self.x["contrasts"], self.x["by_course"]),
        ]:
            for arm, row in scores.items():
                vals = means[arm]
                self.assertAlmostEqual(row["mean"], fsum(v*c["n"] for v, c in zip(vals, courses, strict=True))/self.n)
                self.assertAlmostEqual(row["macro"], fmean(vals))
                self.assertAlmostEqual(row["charged"], row["mean"]+row["actions"]*PRICE/self.n)
                if arm in (first, "plain"):
                    continue
                item = contrasts[first+"-"+arm]
                primary = scores[first]
                self.assertAlmostEqual(item["mean"]["estimate"], primary["mean"]-row["mean"])
                self.assertAlmostEqual(item["tail"]["estimate"], primary["tail"]-row["tail"])
                for table in ("omit_school", "bank_means"):
                    for key, observed in item[table].items():
                        idx = [i for i, c in enumerate(courses)
                               if (c["institution"] != key if table=="omit_school" else BANK[c["institution"]] == key)]
                        total = sum(courses[i]["n"] for i in idx)
                        self.assertAlmostEqual(observed, fsum(courses[i]["n"]*(means[first][i]-vals[i])
                                                              for i in idx)/total)
                if first != "robust":
                    continue
                safe = (min(self.r["external"]["counts"]["partitions"].values()) >= 50
                        and max(item["bank_means"].values()) < 0 and primary["macro"] < row["macro"]
                        and item["mean"]["upper"] < 0 and item["tail"]["upper"] <= .001
                        and item["paired"]["upper"] <= .01 and item["incidence"]["upper"] < .5
                        and primary["charged"] < row["charged"]
                        and (arm != "matched" or primary["mean"] < self.r["uniform_mean"]))
                passed = safe and self.r["strict_cost"][arm]
                self.assertIs(item["risk_pass"], safe)
                self.assertIs(item["joint_pass"], passed)
                self.assertIs(item["worst_pass"], passed and primary["tail"] < row["tail"]
                              and primary["maximum"] <= row["maximum"])
        self.assertEqual(self.r["passes"], sum(v["joint_pass"] for v in self.r["contrasts"].values()))

    def test_reprice_each_panel_separately(self):
        caps = dict(elapsed_ns=120_000_000_000, peak_rss_bytes=512 << 20, write_bytes=64 << 20)
        self.assertIn("exploratory", self.x["scope"])
        for bill, order, verdicts in [(self.bill, PRIMARY, self.r["strict_cost"]),
                                       (self.x["ledger"], EXTRA, self.x["paid"])]:
            both = dict.fromkeys(order[1:], True)
            sizes = {k:set() for k in order}
            for phase in ("serve", "full"):
                panel = bill[phase]
                self.assertEqual(panel["caps"], caps)
                self.assertEqual(panel["lifecycle"], "BLOCKED")
                cpu, bills = {}, {}
                self.assertEqual(set(panel["arms"]), set(order))
                for slot, name in enumerate(order):
                    a = panel["arms"][name]
                    self.assertEqual(len(a["runs"]), 3)
                    bills[name] = []
                    for t, v in enumerate(a["runs"]):
                        self.assertEqual((v["trial"], v["position"]), (t, (slot-4*t)%len(order)))
                        self.assertTrue(all(0 < v[k] <= limit for k, limit in caps.items()))
                        self.assertTrue(v["complete"] and not v["violations"])
                        self.assertTrue(0 <= v["fit_ns"] <= v["cpu_ns"] and v["read_bytes"] > 0)
                        units = v["elapsed_ns"]/1e9*(1+v["peak_rss_bytes"]/2**30)+v["write_bytes"]/2**30
                        self.assertEqual(v["units"], units)
                        bills[name].append(units)
                        sizes[name].add(v["persisted_bytes"])
                    cpu[name] = median(v["cpu_ns"] for v in a["runs"])
                    self.assertEqual(cpu[name], a["median_cpu_ns"])
                    self.assertEqual(median(bills[name]), a["median_units"])
                ref = order[0]
                passed = {k: cpu[ref] <= cpu[k] and all(x <= y for x,y in zip(bills[ref],bills[k]))
                          for k in order[1:]}
                self.assertEqual(panel["paired_cost_pass"], passed)
                self.assertEqual(panel["strict_cost"], all(passed.values()))
                self.assertTrue(panel["within_caps"])
                for k in both:
                    both[k] &= passed[k]
            self.assertEqual(verdicts, both)
            self.assertTrue(all(len(v)==1 and min(v)>0 for v in sizes.values()))
