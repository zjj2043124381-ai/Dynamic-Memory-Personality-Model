"""Synthetic and aggregate checks for the exploratory 10 cell."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from importlib.util import find_spec
import json
from math import log, sqrt
import unittest

HAS_NUMPY = find_spec("numpy") is not None
if HAS_NUMPY:
    from research.round48.guard_risk import CONTROLS, analyze


def columns(x, y):
    return {"guard10": x, **{k: y for k in CONTROLS}}


@unittest.skipUnless(HAS_NUMPY, "paired R48 bootstrap requires NumPy")
class GuardRiskTests(unittest.TestCase):
    def test_joint_family_and_strict_prior_threshold(self):
        x = [0., 1e-14, 2e-14, .5] + [.1]*97
        y = [.3, .3, 0., .1] + [.2]*97
        prior = [0., 0., 0., .2] + [.2]*97
        r = analyze(columns(x, y), prior, 40)
        json.dumps(r, allow_nan=False)
        self.assertEqual((r["seed"], r["draws"], r["people"]), (48001, 2000, 101))
        self.assertEqual((r["status"], r["release"]), ("PARTIAL", "BLOCKED"))
        self.assertTrue(r["exploratory"] and r["reused_panel"])
        self.assertEqual(len(r["summary"]), 11)
        self.assertAlmostEqual(r["sides"]["A"]["mean"]["guard10"], sum(x[:40])/40)
        self.assertAlmostEqual(r["sides"]["B"]["mean"]["guard10"], .1)
        inc = r["incidence"]["switch"]
        self.assertEqual((inc["spared"], inc["new"]), (2, 2))
        self.assertAlmostEqual(inc["joint"][1], sqrt(2*log(22/.025)/101))
        c = r["contrasts"]["switch"]
        self.assertAlmostEqual(c["mean_harm"]["estimate"], (sum(x)-sum(y))/101)
        self.assertAlmostEqual(c["cvar95_harm"]["estimate"], (.4 + 2e-14 - .305)/5.05)
        self.assertFalse(r["summary"]["switch"]["joint"])

    def test_constant_difference_cannot_certify_a_bootstrap_win(self):
        r = analyze(columns([.125]*100, [.375]*100), [.25]*100, 50)
        self.assertIsNone(r["contrasts"]["q"]["mean_harm"]["bootstrap_simultaneous"])
        gates = r["summary"]["q"]
        self.assertTrue(gates["direction"] and gates["incidence"])
        self.assertFalse(gates["mean"] or gates["joint"])

    def test_variable_separation_can_pass_without_releasing(self):
        x = [.05 + i*.0001 for i in range(120)]
        y = [.55 + i*.001 for i in range(120)]
        r = analyze(columns(x, y), [.3]*120, 60)
        self.assertTrue(all(v["joint"] for v in r["summary"].values()))
        self.assertEqual(r["release_gate"], "BLOCKED")

    def test_reject_missing_arm_short_panel_or_bad_prior(self):
        x = [.2]*100
        for scores, prior, split in (({}, x, 50), (columns(x, x), x, 100),
                                     (columns(x, x), x[:-1], 50),
                                     (columns(x, x[:-1]), x, 50),
                                     (columns(x, x), [float("nan")]*100, 50)):
            with self.assertRaises(ValueError):
                analyze(scores, prior, split)


class GuardReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "research" / "round48"
        cls.raw = (root / "factorial.json").read_bytes().replace(b"\r\n", b"\n")
        cls.factorial = json.loads(cls.raw)
        cls.risk, cls.bill = (json.loads((root / name).read_bytes())
                              for name in ("guard_risk.json", "guard_budget.json"))

    def test_selected_cell_and_reused_account_denominators(self):
        r, f, b = self.risk, self.factorial, self.bill
        for obj in (r, f, b):
            self.assertEqual((obj["status"], obj["release"]), ("PARTIAL", "BLOCKED"))
            self.assertTrue(obj["exploratory"])
        self.assertTrue(r["reused_panel"] and r["selected_after_scoring"])
        self.assertFalse(r["adjusted_for_selection"])
        self.assertTrue(r["forward_match"] and r["reverse_match"])
        v = b["validation"]
        self.assertEqual(v["factorial_receipt"], sha256(self.raw).hexdigest())
        self.assertEqual(r["score_hashes"], b["scores"])
        self.assertEqual(set(r["policies"]), set(b["scores"]))
        self.assertEqual((r["people"], r["days"], r["targets"]),
                         (v["accounts"], v["days"], v["targets"]))
        self.assertEqual((r["people"], r["targets"]), (f["accounts"], f["counts"]["targets"]))
        self.assertEqual([r["sides"][k]["n"] for k in "AB"], [f["split"], r["people"]-f["split"]])
        for name, row in r["policies"].items():
            avg = sum(s["n"]*s["mean"][name] for s in r["sides"].values())/r["people"]
            self.assertAlmostEqual(row["mean"], avg, 13)
        for arm, key in (("guard10", "10"), ("switch", "switch")):
            self.assertEqual(r["score_hashes"][arm], f["scores"][key])
            self.assertEqual(r["policies"][arm]["affected"], f["cells"][key]["above_prior"])
            for k in "AB":
                self.assertAlmostEqual(r["sides"][k]["mean"][arm], f["cells"][key][k], 13)
        for k in ("spared", "new"):
            self.assertEqual(r["incidence"]["switch"][k], f["cells"]["10"]["vs_switch"][k])

    def test_family_of_33_contrasts_and_11_crossing_bounds(self):
        r = self.risk
        n, x = r["people"], r["policies"]["guard10"]
        self.assertEqual((r["seed"], r["draws"], r["alpha"], r["incidence_alpha"]),
                         (48001, 2000, .025, .025))
        self.assertAlmostEqual(r["tail_mass_people"], n/20)
        self.assertEqual(len(r["contrasts"]), 11)
        radius = sqrt(2*log(22/.025)/n)
        for arm, c in r["contrasts"].items():
            y, inc = r["policies"][arm], r["incidence"][arm]
            d = (x["affected"]-y["affected"])/n
            self.assertAlmostEqual(d, (inc["new"]-inc["spared"])/n)
            self.assertAlmostEqual(d, inc["difference"])
            self.assertAlmostEqual(inc["joint"][0], max(-1, d-radius))
            self.assertAlmostEqual(inc["joint"][1], min(1, d+radius))
            self.assertAlmostEqual(c["mean_harm"]["estimate"], x["mean"]-y["mean"], 13)
            self.assertAlmostEqual(c["delta_cvar95"]["estimate"], x["cvar95"]-y["cvar95"], 13)
            upper = []
            for k in ("mean_harm", "delta_cvar95", "cvar95_harm"):
                lo, hi = c[k]["bootstrap_simultaneous"]
                self.assertAlmostEqual((lo+hi)/2, c[k]["estimate"], 13)
                self.assertLess(lo, hi)
                upper.append(hi)
            gates = dict(direction=all(s["mean"]["guard10"] < s["mean"][arm]
                                       for s in r["sides"].values()),
                         mean=upper[0] < 0, marginal=upper[1] <= .001,
                         paired=upper[2] <= .01, incidence=d+radius < 0)
            self.assertEqual(r["summary"][arm], dict(**gates, joint=all(gates.values())))
        self.assertEqual({k for k, g in r["summary"].items() if g["paired"]},
                         {"switch", "person48", "unordered_fixed"})

    def test_only_fixed_interpolation_passes_price_and_paired_tail(self):
        r, b = self.risk, self.bill
        self.assertEqual(b["validation"]["adapter"], "common_day_topic_v1")
        controls = set(r["contrasts"])
        prices = controls.copy()
        for phase in ("serve", "full"):
            runs = {k: v["runs"] for k, v in b[phase]["arms"].items()}
            self.assertEqual(set(runs), controls | {"guard10"})
            for arm, rows in runs.items():
                self.assertEqual([v["trial"] for v in rows], [0, 1, 2])
                self.assertTrue(all(v["complete"] and not v["violations"] for v in rows))
            x = runs["guard10"]
            passed = {k: median(v["cpu_ns"] for v in x) <= median(v["cpu_ns"] for v in runs[k])
                      and all(a["units"] <= y["units"] for a, y in zip(x, runs[k], strict=True))
                      for k in controls}
            self.assertEqual(b[phase]["paired_cost_pass"], passed)
            prices.intersection_update(k for k in controls if passed[k])
        self.assertEqual(r["paired_cost_pass"], {k: k in prices for k in controls})
        self.assertEqual({k for k in prices if r["summary"][k]["paired"]}, {"unordered_fixed"})
        self.assertFalse(r["summary"]["unordered_fixed"]["direction"])
        self.assertEqual(r["combined"], {k: k in prices and r["summary"][k]["joint"] for k in controls})
        self.assertFalse(any(r["combined"].values()))
