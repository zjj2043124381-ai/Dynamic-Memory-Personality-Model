"""R47 synthetic and aggregate checks. No download or student records required."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from itertools import product
import json
from pathlib import Path
import unittest

from dmpm.guarded_exit import ARMS, GATE, endpoint, joint, priors, score
from dmpm.step_exit import CHALLENGE, predict
from research.round47.correction import COST, gates, trial
from research.round47.source import minutes, role

ROOT = Path(__file__).resolve().parents[1]/"research"/"round47"
FIT = [.5, .6]


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def fixture(y=0):
    return [[[], [[1, 0, 1], [1, 1, 0], [2, 1, 1], [3, 1, 1]]],
            [[[0, y], [1, y]], [[4, 0, 1]]],
            [[[0, y], [0, y], [1, y]], []],
            [[[0, y]], []]]


def trace(h, arm="guard"):
    tr = []
    predict(h, arm, FIT, trace=tr)
    return tr


class Input(unittest.TestCase):
    def test_cut_minute(self):
        t = datetime(2013, 1, 1, 9, 0)
        events = [(t, 2, [1, 0, 1]), (t, 1, [2, 0, 0]), (t, 8, [0, 1]),
                  (t+timedelta(seconds=50), 3, [3, 0, 0]),
                  (t+timedelta(minutes=1), 4, [1, 1])]
        d = Counter()
        h = minutes(events[::-1], d)
        self.assertEqual(h, [[[], [[2, 0, 0], [1, 0, 1], [3, 0, 0]]], [[[1, 1]], []]])
        self.assertEqual(d["warm"], 1)

    def test_distinct_sources(self):
        t = datetime(2013, 2, 2)
        d = Counter()
        minutes([(t, k, [7, k, 1]) for k in range(4)]+
                [(t+timedelta(minutes=1), 9, [0, 0])], d)
        self.assertEqual(d["warm"], 1)

    def test_roles(self):
        self.assertEqual({role(i) for i in range(1, 500)}, set("ABC"))

    def test_no_evidence_prior(self):
        self.assertEqual(priors([[1, 1], [0, 0], [0, 1]]), [11/21, .5, 10/21])

    def test_manifest(self):
        m = read("budget")["manifest"]
        self.assertEqual(sum(m["flow"].values()), 46674)
        self.assertEqual(sum(m["templates"].values()), 11479)
        self.assertEqual(sum(m["problems"].values()), 47081)
        self.assertEqual(sum(m["dropped"].values())+m["fit_rows"]+
                         sum(s["steps"]+s["context"] for s in m["support"].values()), 6123270)


class Guard(unittest.TestCase):
    def test_envelope(self):
        for i, a, w, out in product((.01, .15, .5, .8, .99), (.01, .3, .55, .99),
                                     (.5, .9), (True, False)):
            p = endpoint(i, a, w, out)
            self.assertTrue(min(i, a)-1e-14 <= p <= max(i, a)+1e-14)
            for y in (0, 1):
                self.assertLessEqual((p-y)**2, (1-w)*(i-y)**2+w*(a-y)**2+1e-14)
            self.assertLessEqual(abs(endpoint(i, a, w, False)-i),
                                 abs(endpoint(i, a, w, True)-i)+1e-14)

    def test_half_clips_first(self):
        self.assertAlmostEqual(joint("half", .95, .6, .2, 5, 1, None), .97)
        self.assertAlmostEqual(joint("half", .05, -.6, -.2, 5, 1, None), .03)

    def test_no_target_feedback(self):
        for arm in CHALLENGE:
            self.assertEqual(trace(fixture(1), arm), trace(fixture(0), arm))

    def test_simultaneous_context(self):
        h = fixture()
        k = deepcopy(h)
        k[1][1][0][-1] = 0
        for arm in CHALLENGE:
            self.assertEqual(trace(h, arm)[0], trace(k, arm)[0])

    def test_two_topic_counts(self):
        t = trace(fixture())
        self.assertEqual([x[1:] for x in t[0]], [(3, 1, .9), (3, 3, .9)])
        self.assertEqual(t[1][0][1:], (4, 2, .9))

    def test_stays_frozen(self):
        h = fixture()
        h[0][1][0][2] = 0
        self.assertEqual({x[3] for row in trace(h) for x in row}, {.5})

    def test_unknown_arm_or_no_context(self):
        for arm in ("guard", "nonexistent", "step_guard"):
            with self.assertRaises(ValueError):
                predict([[[[1, 0]], []]], arm, FIT)

    def test_compressed_exits(self):
        h = fixture()
        for i, (targets, _) in enumerate(h[1:]):
            for j, (k, _) in enumerate(targets):
                _, _, m, w = trace(h)[i][j]
                a = trace(h, "raw")[i][j][0]
                self.assertEqual(trace(h, "step_guard")[i][j], endpoint(FIT[k], a, w, m >= 2))

    def test_one_source_many_steps(self):
        h = fixture()
        h[1][1] = [[1, 0, 1]]*10
        self.assertEqual(trace(h)[1][0][2], 1)
        self.assertEqual(trace(h)[1][:2], trace(h, "hold")[1][:2])


class Repair(unittest.TestCase):
    def test_swap(self):
        a, b = gates([.6], [.3], [.7]), gates([.3], [.6], [.7])
        for k in a:
            self.assertEqual(a[k], b[k][::-1])
        self.assertAlmostEqual(sum(x[1] for x in a["direction"]), -2*COST)

    def test_no_both(self):
        for mu in (.05, .5, .95):
            d = gates([.2], [.8], [mu])
            self.assertLessEqual(sum(x[0] for x in d["direction"]), 1)
            for tight, base in zip(d["cautious"], d["direction"]):
                self.assertFalse(tight[0] and not base[0])

    def test_horizon(self):
        h = fixture()
        s = trial(h, FIT, trace(h))
        self.assertTrue(s[2])
        self.assertEqual(len(s[1]), 3)
        self.assertEqual(s[0], trial(h[:2], FIT, trace(h[:2]))[0])

    def test_orientation_not_identification(self):
        a, b = [trial(h, FIT, trace(h)) for h in (fixture(0), fixture(1))]
        self.assertEqual(a[0], b[0])
        self.assertLess(a[1][0]*b[1][0], 0)

    def test_completeness(self):
        d = read("results")["repair"]
        self.assertEqual(d["at_risk"], [8296, 7573, 6891, 6309])
        self.assertEqual(d["policies"]["never"]["horizon"], 0)
        self.assertEqual(d["policies"]["symmetric"]["accept"]["repair"], 7131)
        self.assertEqual(d["lambda_changes"], 5052)


class Results(unittest.TestCase):
    def test_status(self):
        for k in ("budget", "challenge", "results", "audit"):
            x = read(k)
            self.assertEqual((x["status"], x["release"]), ("PARTIAL", "BLOCKED"))
        self.assertFalse(read("results")["all_numeric_checks"])

    def test_falsification(self):
        for k, n, avoided in (("full", 8296, 133), ("first_exit", 2627, 17)):
            v = read("results")[k]
            self.assertEqual(v["people"], n)
            self.assertEqual(v["incidence"]["equal"]["new"], 0)
            self.assertEqual(v["incidence"]["equal"]["spared"], avoided)
            self.assertFalse(v["joint_pass"]["equal"])
            self.assertFalse(v["harm_pass"])
            self.assertEqual(read("audit")[k]["vs_raw"]["new"], 0)

    def test_components(self):
        d = read("audit")["attribution"]
        self.assertAlmostEqual(d["direction"], d["content"]+d["coefficient"]-d["cost"])
        self.assertAlmostEqual(d["direction"], read("results")["repair"]["policies"]["direction"]["horizon"])

    def test_common_history_hashes(self):
        a, b = read("budget"), read("challenge")
        self.assertEqual(a["manifest"], b["manifest"])
        for arm in ARMS:
            self.assertEqual(a["scores"][arm], b["scores"][arm])


try:
    from research.round47.evaluate import audit_history, budget_check, compare
    AVAILABLE = True
except ModuleNotFoundError as err:
    if err.name not in ("numpy", "psutil"):
        raise
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, "NumPy and psutil required")
class Checks(unittest.TestCase):
    def test_exits(self):
        h = fixture()
        counts = Counter()
        v = audit_history(h, {k: trace(h, k) for k in ARMS}, counts)
        self.assertIsNotNone(v)
        self.assertEqual((counts["exit_pairs"], counts["exit_minutes"], counts["exit_steps"]),
                         (1, 1, 2))

    def test_insufficient(self):
        self.assertEqual(compare([], [], 47002)["status"], "BLOCKED")

    def test_ledger(self):
        for name, arms, required in (("budget", ARMS, GATE),
                                     ("challenge", CHALLENGE, (*GATE, "guard", "step90", "step_person"))):
            b = read(name)
            budget_check(b, arms, required)
            b["serve"]["arms"]["equal"]["runs"][1]["units"] += 1
            with self.assertRaises(ValueError):
                budget_check(b, arms, required)
