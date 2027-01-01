"""Small public fixtures plus published aggregate consistency checks. No data download."""
import copy
import json
from pathlib import Path
import random
import unittest

try:
    import numpy as np
    import psutil
except ImportError:
    raise unittest.SkipTest("EdNet inference checks require NumPy and psutil")

from dmpm.evidence_memory import (ARMS, Evidence, WARM, GRID, fit_table,
                                  inputs, priors, score)
from dmpm.repeat_guard import ARMS as EXTRA, LOCAL, run
from research.round43.evaluate import (budget_check, compare, future_losses,
                                       histories, omit, slices)
from research.round43.sensitivity import audit_case
from research.round43.replication import selections, GATE as EXTRA_GATE
from research.round43.source import account, CUT, NEW, FIELDS

ROOT = Path(__file__).resolve().parents[1]/"research"/"round43"
META = {"q1": (1, 2, 1, "b"), "q2": (2, 2, 1, "d"), "q3": (3, 3, 5, "c")}
FIT = dict(parts=[.5]*8, items=[None, .4, .8, .2], table=list(GRID)*2)


def data(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def records(t0=NEW, n=14):
    return [FIELDS]+[[str(t0+i), str(i+1), "q1", "b", "1"] for i in range(n)]


def example(seed=0, n=56):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        k = rng.randrange(5)
        out.append([k, 5 if k == 3 else 1,
                    [[q, rng.randrange(2)] for q in ([3] if k == 3 else [1, 2])]])
    return out


def cycle(n=24):
    return [[i % 5, 1, [[1, i % 5 % 2]]] for i in range(n)]


class Cohort(unittest.TestCase):
    def test_correctness_and_time_grouping(self):
        r = records()
        r.insert(2, [str(NEW), "1", "q2", "a", "10"])
        era, h = account(iter(r), META)
        self.assertEqual((era, len(h), h[0]), ("test", 14, [2, 1, [[1, 1], [2, 0]]]))

    def test_rank_eras_and_cap(self):
        self.assertEqual(account(iter(records(CUT)), META)[0], "gap")
        self.assertEqual(account(iter(records(CUT-10)), META)[0], "short")
        self.assertEqual(len(account(iter(records(n=111)), META)[1]), 110)

    def test_cut_crossing_is_omitted_as_a_whole(self):
        r = records(CUT-12, 12)
        r.append([str(CUT), "12", "q2", "d", "3"])
        era, h = account(iter(r), META)
        self.assertEqual((era, len(h)), ("old", 11))

    def test_exclusions(self):
        for key, reason in (("q1", "duplicate_in_group"), ("q3", "ambiguous_context"),
                            ("q0", "invalid_item")):
            r = records()
            r.insert(2, [str(NEW), "1", key, "a", "3"])
            self.assertEqual(account(iter(r), META)[0], reason)
        r = records()
        r[2][0] = r[1][0]
        self.assertEqual(account(iter(r), META)[0], "ambiguous_order")

    def test_bad_header(self):
        with self.assertRaises(ValueError):
            account(iter([["wrong"]]), META)

    def test_prior_fallback(self):
        p = priors([[[2, 1, [[1, 1]]]]])
        pred = inputs([2, 1, [[1, 0], [100, 1]]], p)
        self.assertAlmostEqual(pred[0], (1+20*2/3)/21)
        self.assertAlmostEqual(pred[1], 2/3)
        with self.assertRaises(ValueError):
            priors([])


class Causality(unittest.TestCase):
    def test_effective_count_not_rows(self):
        m = Evidence()
        for b in (1, 1, 1, 2):
            m.add(b, .5 if b == 1 else -.5)
        self.assertEqual(m.effective(), 1.6)
        self.assertAlmostEqual(m.distinct(), 0.)
        self.assertAlmostEqual(m.offset("ess"), .25*1.6/7.6)
        self.assertEqual(m.offset("raw"), .1)

    def test_identity_without_recurrence(self):
        h = example()
        for j, b in enumerate(h):
            b[0] = j
        for arm in ("source", "ess"):
            self.assertAlmostEqual(score(h, arm, FIT), score(h, "raw", FIT))

    def test_repeat_not_exact_deduplication(self):
        m = Evidence()
        m.add(1, .3)
        m.add(1, -.3)
        self.assertAlmostEqual(m.distinct(), 0.)
        m.add(1, -.3)
        self.assertLess(m.distinct(), 0.)

    def test_never_peek(self):
        original = example(3)
        for t in (10, 11, 14, 31):
            changed = copy.deepcopy(original)
            for _, _, items in changed[t:]:
                for event in items:
                    event[1] ^= 1
            for arm in ARMS:
                for d in (0, 1):
                    a, b = [], []
                    score(original, arm, FIT, trace=a, delay=d)
                    score(changed, arm, FIT, trace=b, delay=d)
                    end = t-WARM+1+d
                    self.assertEqual([r[0] for r in a[:end]], [r[0] for r in b[:end]])

    def test_delayed_denominator(self):
        h = [[i, 1, [[1, 1]]] for i in range(11)]
        for p in ("raw", "source", "ess", "section"):
            tr = []
            score(h, p, FIT, delay=1, trace=tr)
            self.assertAlmostEqual(tr[0][2], .6*9/15)

    def test_block_commitment(self):
        h = example()
        trace = []
        score(h, "future", FIT, trace=trace)
        for i, row in enumerate(trace):
            self.assertEqual(row[3:], trace[i-i % 4][3:])

    def test_opening_only_and_incomplete(self):
        panel = [example(i, 11) for i in range(17)]
        self.assertEqual(fit_table(panel, FIT, True), fit_table(panel, FIT))
        with self.assertRaises(ValueError):
            fit_table([], FIT)
        with self.assertRaises(ValueError):
            score(panel[0], "future", {**FIT, "table": [1.]*8})

    def test_copy_fixed_clock(self):
        h = [[t, 1, [[1, t % 2]]] for t in range(15)]
        seq = list(histories(h, FIT))
        single = future_losses(seq, 10, 1, -1)
        extra = future_losses(seq, 10, 8, -1)
        self.assertEqual(len(single["source"]), 4)
        self.assertEqual(single["source"], extra["source"])
        self.assertNotEqual(single["raw"], extra["raw"])
        with self.assertRaises(ValueError):
            future_losses(seq, 11, 8, 1)

    def test_first_surprise_censoring(self):
        h = [[i, 1, [[1, 0]]] for i in range(10)]+[[11, 1, [[1, 1]]]]
        tr = []
        score(h, "source", FIT, trace=tr)
        self.assertEqual(omit(list(histories(h, FIT)), tr), "censored")

    def test_mixed_group_contributes_to_two_strata(self):
        h = [[0, 1, [[1, 1]]]]*10+[[0, 1, [[1, 1], [2, 0]]]]
        traces = {p: [] for p in ARMS}
        for p in ARMS:
            score(h, p, FIT, trace=traces[p])
        sets = slices(h, traces)
        for k in ("first_question", "repeat_question", "repeat_bundle"):
            self.assertEqual(len(sets[k]), 1)
        self.assertNotIn("first_bundle", sets)


class Replication(unittest.TestCase):
    def test_boundary_is_not_an_in_sample_run(self):
        h = cycle(12)
        r = audit_case(h, FIT)
        self.assertEqual(r["category"], "warm_or_boundary")
        self.assertTrue(r["exposure"])
        self.assertEqual(r["delayed"], 0.)
        self.assertIsNone(r["first"])

    def test_eligibility_precedes_first_outcome(self):
        h = [[i, 1, [[1, i % 2]]] for i in range(10)]
        h.extend(copy.deepcopy(h[:3]))
        r = audit_case(h, FIT)
        self.assertEqual(r["category"], "scored")
        self.assertEqual(r["first"][1], 1)
        h[-1][2][0][1] ^= 1
        r = audit_case(h, FIT)
        self.assertEqual(r["category"], "no_run")
        self.assertEqual(r["first"][1], 0)
        self.assertLess(r["first"][0], 0.)

    def test_reference_and_trace(self):
        for h in (example(4), cycle(), example(12, 110)):
            for p in EXTRA:
                tr = []
                value = run(h, p, FIT, trace=tr)
                self.assertEqual(value, run(h, p, FIT))
                if p not in LOCAL:
                    self.assertAlmostEqual(value, score(h, p, FIT), places=12)

    def test_two_matches_before_trigger(self):
        tr = []
        run(cycle(), "guard", FIT, tr)
        self.assertEqual([x[5] for x in tr[5:8]], [.125, .125, .75])
        self.assertIn("with_run", selections(tr))
        self.assertNotIn("prefix", selections(tr))

    def test_no_current_match_required(self):
        a, b = [], []
        h = cycle()
        run(h, "guard", FIT, a)
        h[12][2][0][1] ^= 1
        run(h, "guard", FIT, b)
        self.assertEqual(a[12][6], b[12][6])
        self.assertTrue(b[12][2])
        self.assertFalse(b[13][2])
        self.assertTrue(a[13][2])

    def test_changed_lag_resets_guard(self):
        h = cycle()
        h[12][0] = 4
        tr = []
        run(h, "guard", FIT, tr)
        self.assertFalse(tr[12][2])

    def test_first_only_outside_repeats(self):
        h = example(1)
        for j, b in enumerate(h):
            b[0] = j
        self.assertEqual(run(h, "guard", FIT), run(h, "once", FIT))
        self.assertEqual(run(h, "guard", FIT), run(h, "local_equal", FIT))

    def test_new_question_in_known_bundle(self):
        h = cycle(11)
        h[10][2] = [[2, 1]]
        a, b = [], []
        run(h, "guard", FIT, a)
        run(h, "once", FIT, b)
        self.assertEqual(a[-1][6], b[-1][6])


class Published(unittest.TestCase):
    def test_counter_integrity(self):
        budget = data("budget")
        budget_check(budget)
        budget["serve"]["arms"]["raw"]["runs"][0]["units"] = 0.
        with self.assertRaises(ValueError):
            budget_check(budget)

    def test_rank_separation(self):
        primary = data("budget")["manifest"]
        other = data("replication_budget")
        budget_check(other, EXTRA, EXTRA_GATE)
        self.assertEqual(primary["excluded_probe"]+primary["inspected"]+1,
                         other["manifest"]["second"]["first_rank"])
        self.assertNotEqual(primary["panels"]["test"]["sha256"], other["manifest"]["second"]["sha256"])

    def test_results_accounting(self):
        for key, arms in (("results", ARMS), ("replication", EXTRA)):
            r = data(key)
            self.assertEqual(r["risk"]["people"], 2400)
            self.assertEqual((r["status"], r["release"]), ("PARTIAL", "BLOCKED"))
            self.assertEqual(set(r["risk"]["policies"]), set(arms))
        d = data("results")["diagnostics"]
        self.assertEqual(d["counts"]["censored"]+d["counts"]["no_surprise"]+
                         d["write_gain"]["n"], 2400)
        with self.assertRaises(ValueError):
            compare({})
