"""R45 offline controls. No individual histories or network requests."""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import unittest

from dmpm.quiz_trust import (ARMS, GATE, Revisions, Votes, disagree, offer, priors,
                             project, score)
from research.round45.source import packet, partition

ROOT = Path(__file__).resolve().parents[1]/"research"/"round45"
FIT = [.5, .6, .7]


def history(n=8):
    return [[[], [[i, int(i >= 6), int(i < 6)]]] for i in range(n)] + [
        [[[1, 0], [0, 1]], [[0, 1, 1]]], [[[1, 1]], []]]


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def forecasts(h, arm):
    tr = []
    score(h, arm, FIT, trace=tr)
    return [[t[0] for t in group] for group in tr]


class SourceIsolation(unittest.TestCase):
    def test_cross_role_and_omnibus(self):
        roles, owner = partition({**{k: {1, 2} for k in range(90)}, 100: set(range(101))})
        self.assertEqual(set(roles.values()), set("ABC"))
        self.assertNotIn(100, roles)
        self.assertEqual(owner, {1: "A", 2: "A"})

    def test_minute_target_and_context(self):
        from collections import Counter
        rows = [("2019-10-05 00:00", 2, 1, 0, 0), ("2019-10-05 00:00", 1, 2, 1, 1),
                ("2019-10-05 00:01", 3, 1, 1, 1), ("2019-10-05 00:02", 4, 3, 1, 0)]
        dropped = Counter()
        p = packet(rows, "A", {1: "C", 2: "A", 3: "B"},
                   {1: "A", 2: "C", 3: "A", 4: "B"}, dropped)
        self.assertEqual(p, [[[[1, 1]], [[1, 0, 0]]]])
        self.assertEqual(dropped, {"cross_role": 1, "other_pool": 1})

    def test_cut_and_foreign_answers(self):
        from collections import Counter
        rows = [("2019-09-30 23:59", 2, 1, 0, 1), ("2019-10-01 00:00", 1, 1, 1, 1),
                ("2019-09-30 00:00", 3, 3, 0, 0)]
        self.assertEqual(packet(rows, None, {1: "C", 3: "A"}, {1: "C", 2: "C", 3: "A"},
                                Counter()), [[0, 1]])
        with self.assertRaises(ValueError):
            packet(rows+rows, "A", {}, {}, Counter())

    def test_missing_part_prior(self):
        self.assertEqual(priors([[0, 1], [2, 0]]), [2/3, .5, 1/3])

    def test_target_flip(self):
        h = history()
        changed = deepcopy(h)
        for target, _ in changed:
            for r in target:
                r[1] = 1-r[1]
        for a in ARMS:
            self.assertEqual(forecasts(h, a), forecasts(changed, a))

    def test_same_minute_context_cannot_change_target(self):
        h = history()
        changed = deepcopy(h)
        changed[-2][1] *= 8
        for a in ARMS:
            self.assertEqual(forecasts(h, a)[0], forecasts(changed, a)[0])
            self.assertEqual(forecasts(h[:-1], a)[0], forecasts(h, a)[0])

    def test_average_by_minute(self):
        h = [[[[1, 1]]*4, []], [[[1, 0]], []]]
        self.assertAlmostEqual(score(h, "item", FIT), (.16+.36)/2)

    def test_invalid_panel(self):
        for arm in ("item", "arbitrary"):
            with self.assertRaises(ValueError):
                score([], arm, FIT)


class SourceTrust(unittest.TestCase):
    def test_shrunk_vote(self):
        x = Votes()
        x.add(7, .25)
        x.add(7, -.25)
        x.add(8, .5)
        self.assertEqual(x.offset(), .5/8)
        x.revise(7, -.25, .25)
        self.assertEqual(x.offset(), .75/8)

    def test_zero_sign(self):
        x = Votes()
        for y in (1, 1, 0, 0, 0, 1):
            x.add(7, y-.5)
        self.assertAlmostEqual(x.offset(), 0)
        self.assertFalse(disagree(.1, x.offset()))
        self.assertTrue(disagree(.1, -1e-9))
        self.assertFalse(disagree(-.4, 1e-17))

    def test_upper_bound_both_labels(self):
        for a in range(1, 100):
            c = a/100
            for j in range(1, 100):
                p = project(c, j/100)
                for y in (0, 1):
                    self.assertLessEqual((p-y)**2-(c-y)**2, .005+1e-14)
                self.assertAlmostEqual(p, project(c, p))
        with self.assertRaises(ValueError):
            project(.5, 1.1)

    def test_middle_only(self):
        for n in (0, 1, 4, 15, 35):
            x = offer("clock", .6, .2, -.1, n, 1)
            for a in ("bounded", "ratio", "strength", "free"):
                self.assertEqual(offer(a, .6, .2, -.1, n, 1), x)
        for n in (5, 14):
            self.assertNotEqual(offer("clock", .6, .2, -.1, n, 1),
                                offer("bounded", .6, .2, -.1, n, 1))

    def test_ablations(self):
        g, local = .2, -.1
        self.assertAlmostEqual(offer("clock", .5, g, local, 8, 0), .525)
        self.assertAlmostEqual(offer("ratio", .5, g, local, 8, 0), .575)
        self.assertAlmostEqual(offer("free", .5, g, local, 8, 0), .5+.075*5/12)
        self.assertAlmostEqual(offer("strength", .5, g, local, 8, 0), .5+.025*5/12)

    def test_explicit_versions(self):
        a = Revisions(FIT)
        self.assertEqual(a.apply(12, 1, 4, 0, 0), "new")
        self.assertEqual(a.apply(12, 1, 4, 0, 0), "duplicate")
        self.assertEqual(a.apply(13, 1, 4, 0, 1), "new")
        self.assertEqual(a.global_votes.rows[4], (2, 0.))
        self.assertEqual(a.apply(12, 2, 4, 0, 1), "replaced")
        self.assertEqual(a.apply(12, 1, 4, 0, 0), "stale")
        self.assertEqual(a.global_votes.rows[4], (2, .5))
        self.assertEqual(a.parts[0].rows[4], (2, .5))
        self.assertEqual(a.apply(12, 3, 4, 0, 0), "replaced")
        self.assertEqual(a.global_votes.rows[4], (2, 0.))

    def test_single_pass_prior_and_ambiguous_ids(self):
        r = Revisions(iter([.5]))
        for bad in (True, False, None, "", "   ", 1.0, []):
            for row in ((bad, 1, 0, 0, 1), (2, 1, bad, 0, 1), (2, 1, 0, 0, bad)):
                with self.assertRaises(ValueError):
                    r.apply(*row)
        self.assertEqual(r.global_votes.rows, {})
        self.assertEqual(r.events, {})
        self.assertEqual(r.apply(10, 1, "quiz", 0, 1), "new")
        self.assertEqual(r.parts[0].rows, r.global_votes.rows)
        self.assertEqual(r.parts[0].offset(), .5/7)

    def test_bad_edits_atomic(self):
        r = Revisions(FIT)
        r.apply(9, 1, 2, 0, 0)
        for row in [(9, 2, 3, 0, 1), (9, 2, 2, 1, 0), (9, 1, 2, 0, 1), (9, 3, 2, 0, 1),
                    (10, 2, 2, 0, 1), (10, 1, 2, 5, 1), (10, 0, 2, 0, 1)]:
            with self.assertRaises(ValueError):
                r.apply(*row)
        self.assertEqual(r.events, {9: (1, 2, 0, 0)})
        self.assertEqual(r.global_votes.rows[2], (1, -.5))

    def test_ledger_coverage(self):
        b = read("budget")
        m = b["manifest"]
        self.assertEqual(m["original"], sum(m["dropped"].values())+m["fit_rows"]+
                         sum(r["context"]+r["targets"] for r in m["support"].values()))
        self.assertEqual(sum(m["flow"].values()), 4918)
        self.assertEqual(set(b["scores"]), set(ARMS))
        self.assertEqual(len(set(b["models"].values())), 1)
        for phase in ("serve", "full"):
            self.assertTrue(b[phase]["within_caps"])
            self.assertFalse(b[phase]["strict_cost"])

    def test_published_risk_gates(self):
        d = read("results")
        self.assertEqual((d["status"], d["release"]), ("PARTIAL", "BLOCKED"))
        self.assertFalse(d["all_numeric_checks"])
        self.assertLessEqual(d["max_possible_clock_excess"], .005+1e-14)
        for key, n in (("full", 2716), ("middle", 1755)):
            v = d[key]
            self.assertEqual(v["people"], n)
            self.assertEqual(sum(x["n"] for x in v["sides"].values()), n)
            self.assertEqual(set(v["joint_pass"]), set(GATE))
            self.assertFalse(any(v["joint_pass"].values()))
            self.assertFalse(v["harm_pass"])


try:
    from research.round45.audit import policies, rational_check
    from research.round45.evaluate import budget_check, intervention
    AVAILABLE = True
except ModuleNotFoundError as error:
    if error.name not in ("numpy", "psutil"):
        raise
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, "requires NumPy and psutil")
class Audit(unittest.TestCase):
    def test_rational_crosscheck(self):
        seen = {8: [(0, 1), (0, 0)]}
        rational_check(seen, [Fraction(1, 2)], 0, 0., 1e-18)
        with self.assertRaises(ValueError):
            rational_check(seen, [Fraction(1, 3)], 0, .1, 0.)

    def test_sparse_contrast(self):
        for n, m in ((4, 0), (15, 0), (7, 2)):
            self.assertEqual(len(set(policies(.5, .2, -.1, n, m)[:3])), 1)

    def test_counterexample_switch(self):
        v = intervention()
        self.assertEqual(v["probability"]["original"], v["probability"]["eight_copies"])
        self.assertEqual(v["probability"]["corrected"], v["probability"]["stale"])
        low, high = v["expected_brier"].values()
        self.assertGreater(low["corrected"], low["original"])
        self.assertLess(high["corrected"], high["original"])

    def test_tariff_integrity(self):
        b = read("budget")
        budget_check(b, ARMS, GATE)
        b["serve"]["arms"]["bounded"]["runs"][1]["cpu_ns"] = 0
        with self.assertRaises(ValueError):
            budget_check(b, ARMS, GATE)
