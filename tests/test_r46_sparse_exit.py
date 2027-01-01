"""Offline R46 unit, integration and failure-path tests. No raw records required."""
from collections import Counter
from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import unittest

from dmpm.quiz_trust import JOINT, score as original
from dmpm.sparse_exit import ARMS, GATE, priors, score
from research.round46 import correction
from research.round46.source import bucket, CUT, packet, role

ROOT = Path(__file__).resolve().parents[1]/"research"/"round46"
FIT = [.67, .4, .82]


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def fixture():
    return [
        [[], [[i, 0, 1] for i in range(5)]],
        [[[1, 1]], [[5, 1, 0], [5, 1, 1]]],
        [[[1, 0]], [[6, 1, 1]]],
        [[[1, 1], [2, 0]], [[i, 0, 0] for i in range(7, 15)]],
        [[[2, 1]], []],
    ]


def trace(h, arm="sparse", scorer=score):
    tr = []
    scorer(h, arm, FIT, trace=tr)
    return tr


class SourceTests(unittest.TestCase):
    def test_first_before_screening(self):
        m = {"a": (0, 0, "C"), "b": (1, 1, "A"), "c": (2, 0, "B")}
        rows = [(CUT, 11, "a", "x", "correct"), (CUT, 3, "a", "x", "hint"),
                (CUT, 6, "a", "y", "bad"), (CUT, 7, "a", "y", "correct"),
                (CUT, 8, "b", "x", "correct"), (CUT, 9, "c", "x", "incorrect")]
        d = Counter()
        self.assertEqual(packet(rows, "A", m, d), [[[[1, 1]], [[0, 0, 0]]]])
        self.assertEqual(d, dict(other_pool=1, repeat=2, unknown=1))

    def test_cut_and_holdout(self):
        before = CUT-timedelta(minutes=1)
        rows = [(CUT, 1, "x", "s", "correct"), (before, 4, "x", "s", "incorrect"),
                (before, 5, "y", "s", "correct"), (CUT, 2, "x", "v", "hint")]
        m = {"x": (0, 1, "C"), "y": (1, 0, "A")}
        self.assertEqual(packet(rows, None, m, Counter()), [[1, 0]])

    def test_exact_bucket(self):
        self.assertNotEqual(bucket("problem", "one"), bucket("problem", "one "))
        self.assertEqual({role(str(i)) for i in range(100)}, set("ABC"))

    def test_prior(self):
        self.assertEqual(priors([[0, 1], [0, 1]], 2), [17/22, .75])

    def test_flow(self):
        v = read("budget")["manifest"]
        self.assertEqual(sum(v["flow"].values()), 333)
        self.assertEqual(sum(v["pools"].values()), 300)
        self.assertEqual(sum(v["dropped"].values())+v["fit_rows"]+
                         sum(x["targets"]+x["context"] for x in v["support"].values()), 194947)


class ForecastTests(unittest.TestCase):
    def test_reference(self):
        for a in set(JOINT).intersection(ARMS):
            self.assertEqual(trace(fixture(), a), trace(fixture(), a, original))

    def test_activation_and_topic_exit(self):
        h = fixture()
        t = trace(h)
        self.assertEqual([x[0][1:3] for x in t], [(5, 0), (6, 1), (7, 2), (15, 0)])
        self.assertEqual(t[:2], trace(h, "bounded")[:2])
        self.assertEqual(t[2][0], trace(h, "clock")[2][0])
        self.assertEqual(t[2][1], trace(h, "bounded")[2][1])
        self.assertEqual(t[-1], trace(h, "clock")[-1])
        self.assertEqual(trace(h, "sparse_one")[1], trace(h, "clock")[1])

    def test_both_outcomes(self):
        h = fixture()
        for a, b in zip(trace(h), trace(h, "clock")):
            for (p, *_), (c, *_) in zip(a, b):
                for y in (0, 1):
                    self.assertLessEqual((p-y)**2-(c-y)**2, .005+1e-14)

    def test_no_target_write_or_same_minute(self):
        h = fixture()
        other = deepcopy(h)
        for t, _ in other:
            for row in t:
                row[1] ^= 1
        for a in ARMS:
            self.assertEqual(trace(h, a), trace(other, a))
            self.assertEqual(trace(h, a)[0], trace([h[0], [h[1][0], []]], a)[0])

    def test_invalid_arm_and_no_coverage(self):
        for a in ("sparse", "unknown", "item"):
            with self.assertRaises(ValueError):
                score([], a, FIT)

    def test_duplicate_problem_gets_one_vote(self):
        h = fixture()
        h[0][1] *= 4
        self.assertEqual(trace(h), trace(fixture()))


class RevisionTests(unittest.TestCase):
    def test_interchange_and_no_mutation(self):
        h = fixture()
        f = correction.flip(h)
        self.assertEqual(correction.flip(f), h)
        self.assertEqual(h, fixture())
        r = correction.contrast(h, FIT, trace(h))
        s = correction.contrast(f, FIT, trace(f))
        self.assertEqual(r["predicted"], s["predicted"])
        self.assertEqual(r["repair"], s["corrupt"])
        self.assertEqual((r["h"], r["steps"]), (4, 5))
        self.assertAlmostEqual(r["repair"]+r["corrupt"], -2*correction.COST)

    def test_decision_horizon(self):
        h = fixture()
        def estimate(v):
            return correction.contrast(v, FIT, trace(v))
        self.assertEqual(estimate(h)["predicted"], estimate(h[:2])["predicted"])
        self.assertEqual(estimate(h), estimate(h+[[[[0, 0]], []]]))
        self.assertEqual(estimate(h[:2])["h"], 1)
        self.assertIsNone(estimate(h[1:2]))

    def test_price(self):
        self.assertLess(correction.decision([.5], [.507]), 0)
        self.assertGreater(correction.decision([.5], [.508]), 0)
        with self.assertRaises(ValueError):
            correction.decision([.5], [])

    def test_stress(self):
        r = read("results")["correction_stress"]
        self.assertEqual(sum(r["horizon"].values()), 185)
        for a, x in r["policies"].items():
            self.assertAlmostEqual(x["loss"]+x["gain"], r["policies"]["never"]["loss"])
            self.assertAlmostEqual(x["signed_error"]+x["current_minus_predicted"]+
                                   x["future_minus_current"], 0)
        self.assertEqual(r["policies"]["selective"]["accepted"], 110)


class Reports(unittest.TestCase):
    def test_status(self):
        for name in ("budget", "results", "audit"):
            v = read(name)
            self.assertEqual((v["status"], v["release"]), ("PARTIAL", "BLOCKED"))
        r = read("results")
        self.assertFalse(r["all_numeric_checks"])
        self.assertEqual(r["stages"]["exit_local"]["n"], 3)
        self.assertEqual(r["support"]["active_targets"], 1660)
        self.assertLessEqual(r["max_possible_clock_excess"], .005+1e-14)
        for name, n in (("full", 208), ("middle", 179)):
            panel = r[name]
            self.assertEqual(panel["people"], n)
            self.assertEqual(set(panel["joint_pass"]), set(GATE))
            self.assertFalse(any(panel["joint_pass"].values()) or panel["harm_pass"])
            self.assertEqual(panel["policies"]["sparse"]["affected"],
                             read("audit")[name]["affected"]["sparse"])
        self.assertEqual(r["middle"]["incidence"]["clock"]["mcnemar_two_sided"], .0078125)

    def test_fixed_shrinkage(self):
        audit = read("audit")
        for key in ("full", "middle"):
            for anchor in ("clock", "equal"):
                for strength in ("50", "90"):
                    row = audit[key]["relative_"+anchor][anchor+strength]
                    self.assertEqual(row["new"], 0)

    def test_pointwise_interval_is_not_account_protection(self):
        a, c, d = (.5, .5), (.62, .34), (.6199, .341)
        for prior, p, q in zip(a, c, d):
            self.assertTrue(min(prior, p) <= q <= max(prior, p))
            for y in (0, 1):
                self.assertLessEqual((q-y)**2-(p-y)**2, .005)
        self.assertAlmostEqual(sum(x*x for x in c), .5)
        self.assertGreater(sum(x*x for x in d), .5)

    def test_allocation(self):
        r = read("audit")
        self.assertTrue(r["exploratory"])
        self.assertEqual(r["new"]["n"], 8)
        self.assertAlmostEqual(sum(r["expanded_and_other"]),
                               r["new"]["mean"]["sparse"]-r["new"]["mean"]["clock"])
        x = r["allocation"]
        self.assertAlmostEqual(x["selected"], read("results")["correction_stress"]
                               ["policies"]["selective"]["gain"])
        self.assertEqual(x["plus_count"]["exchangeable"], 0)
        self.assertAlmostEqual(x["plus_count"]["mean"], x["selected"])
        self.assertLess(x["cautious"]["gain"], 0)
        self.assertGreater(x["cautious"]["current"], 0)


try:
    from research.round46.audit import alternatives, directional, proposal
    from research.round46.evaluate import budget_check
    AVAILABLE = True
except ModuleNotFoundError as error:
    if error.name not in ("numpy", "psutil"):
        raise
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, "requires NumPy and psutil")
class AuditTests(unittest.TestCase):
    def test_sensitivity(self):
        from research.round46.audit import break_even
        v = break_even(read("budget"))
        self.assertEqual(v, read("audit")["break_even"])
        self.assertLess(v["full"]["factor"], 1)

    def test_ledger(self):
        b = read("budget")
        budget_check(b, ARMS, GATE)
        self.assertEqual(len(b["scores"]), 17)
        for phase in ("serve", "full"):
            self.assertFalse(b[phase]["strict_cost"])
            self.assertTrue(b[phase]["within_caps"])
        for key in ("position", "units", "trial"):
            bad = deepcopy(b)
            bad["serve"]["arms"]["sparse"]["runs"][1][key] += 1
            with self.assertRaises(ValueError):
                budget_check(bad, ARMS, GATE)

    def test_saturation_order(self):
        h = [[[], [[i, 0, 1] for i in range(5)]], [[[1, 0]], []]]
        out = {}
        for arm in ("item", "clock", "equal", "sparse"):
            tr = []
            score(h, arm, [.1, .95], trace=tr)
            out[arm] = tr[0][0][0]
        self.assertEqual(alternatives(*out.values(), True)[2], .99)
        self.assertEqual(.5*(out["item"]+out["equal"]), .97)
        self.assertEqual(read("audit")["counts"]["damp_not_postclip"], 0)

    def test_direction_symmetry(self):
        self.assertEqual(directional([.6], [.4], [.8], 0), (True, False))
        self.assertEqual(directional([.4], [.6], [.8], 0), (False, True))
        self.assertEqual(directional([.4], [.6], [.501], .01), (False, False))

    def test_future_cannot_change_choice(self):
        def action(h):
            tr = trace(h)
            r = proposal(h, FIT, tr, "A", correction.contrast(h, FIT, tr))
            return [r[k] for k in ("cell", "sources", "take", "drop", "cautious")]
        h = fixture()
        self.assertEqual(action(h), action([h[0], [[[1, 0]], []]]))

    def test_exploratory_segment(self):
        self.assertEqual(alternatives(.2, .3, .4, .1, True), (.2, .2, .3))
        self.assertEqual(alternatives(.8, .7, .5, .4, True), (.7, .8, .7))
        self.assertEqual(alternatives(.2, .3, .4, .1, False), (.3, .4, .4))
