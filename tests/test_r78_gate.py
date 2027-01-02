"""R78 matched-anchor tests, entirely fictional student records."""
from copy import deepcopy
from importlib.util import find_spec
from math import isclose
from unittest import TestCase, skipUnless
from unittest.mock import patch

from dmpm.activation_cost import encode
from research.round66 import meter
from research.round78 import gate as g, replay as r


A, B, C, U = (0, 1, -1, 2), (0, 3, -1, 1), (1, 9, -1, 1), (1, 0, -1, 1)


def data():
    rows = []
    for j in range(110):
        flag = int(j%4 == 0)
        h = [(A, flag), (B, 1-flag), (C, flag), (C, j%2)]
        rows.append([j, j, "fit", h, [(A, flag), (C, 1-flag), (U, j%2)]])
    hold = [[111, 1, "first", [], [(A, 1), (U, 0)]],
            [111, 2, "first", [(A, 1), (B, 0), (C, 1), (C, 1)], [(A, 0), (U, 1)]],
            [111, 3, "first", [(A, 0), (B, 1), (U, 0), (U, 0)], [(B, 1), (C, 0)]],
            [111, 4, "first", [(C, 1)]*7, [(A, 0), (B, 1), (U, 1)]]]
    schema = "r66-frozen-v1"
    return (dict(schema=schema, rows=rows, stage="dev"), dict(schema=schema, rows=hold, stage="validation"))


class ForbiddenAnswer:
    def __getitem__(self, i):
        if i == 0:
            return C
        raise AssertionError("accessed a response without permission")


@skipUnless(find_spec("numpy"), "R78 full controls require NumPy")
class AdmissionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = data()
        cls.heads = g.fit(cls.train)
        cls.scores = {a:g.losses(cls.test, cls.heads[a], a) for a in g.ARMS}

    def test_meter_and_separate_refit(self):
        with patch.object(meter, "read", return_value=({}, self.train)):
            lock = meter.train("dummy", engine=g, registration="mock")
        meter._check(g, lock, "mock")
        for a in g.ARMS:
            h = g.subset(lock["models"]["1"], a)
            self.assertEqual(encode(h), encode(g.fit(self.train, a)))
            self.assertEqual(self.scores[a], g.losses(self.test, h, a))

    def test_independent_crossfit_replay_all_arms(self):
        with patch.object(g, "fit", side_effect=AssertionError),\
             patch.object(g, "forecasts", side_effect=AssertionError),\
             patch.object(g.old, "_estimate", side_effect=AssertionError):
            audit = r.compare(self.train, self.test, self.heads, self.scores)
        self.assertEqual(audit["counts"]["cold_queries"], 2)
        self.assertEqual(audit["counts"]["donor_queries"], 4)
        self.assertEqual(audit["counts"]["cold_mismatch"], 0)
        self.assertLess(audit["max_score_error"], 1.e-12)
        self.assertLess(audit["max_refit_error"], 1.e-10)
        self.assertEqual(audit["route_gain_vs_modified"]["matched_person"]["people"], 2)

    def test_crossfit_pair_disjoint_and_calibration_not_training(self):
        folds = []
        sample = g.sample
        def inspect(rows, base):
            train_schools = folds[-1]
            held = {r[0] for r in rows}
            self.assertTrue(train_schools.isdisjoint(held))
            yield from sample(rows, base)

        original = g._flat
        def remember(rows):
            folds.append({r[0] for r in rows})
            return original(rows)
        with patch.object(g, "_flat", side_effect=remember),\
             patch.object(g, "sample", side_effect=inspect):
            g.fit(self.train, "route")
        self.assertEqual(len(folds), 5)
        self.assertTrue(all(not any(g.group(i) == 0 for i in x) for x in folds))
        self.assertTrue(all(sum(i in x for x in folds[1:]) == 3 for i in folds[0]))
        other = deepcopy(self.train)
        for school, _, _, old, new in other["rows"]:
            if g.group(school) == 0:
                old.clear()
                new[:] = [(A, 1)]
        changed = g.fit(other, "route")
        self.assertEqual(changed["base"], self.heads["route"]["base"])
        self.assertEqual(changed["dose"], self.heads["route"]["dose"])
        self.assertEqual(changed["allow"], [False]*4)

    def test_cold_start_and_absent_other_have_identical_per_query_predictions(self):
        for h in ([], [(A, 1)], [(B, 0), (B, 1)]):
            row = [None]*3+[h, [[A], [B], [A]]]
            outputs = [tuple(g.forecasts(row, g.compile_model(self.heads, a))) for a in g.LOCAL]
            self.assertEqual(len(set(outputs)), 1)
            if not h:
                self.assertEqual(outputs[0][0], self.heads["same"]["base"]["coefficients"][0][0])

    def test_disallowed_extra_values_never_used(self):
        row = [None]*3+[[(A, 1), ForbiddenAnswer()], [[A]]]
        for a in ("same", "amount", "route", "pre"):
            model = deepcopy(self.heads[a])
            if a in ("pre", "route"):
                model["allow"] = [False]*4
            next(g.forecasts(row, g.compile_model(model, a)))
        with self.assertRaises(AssertionError):
            next(g.forecasts(row, g.compile_model(self.heads, "full")))

    def test_alias_amount_and_payload_separated(self):
        def read(a, bit):
            row = [None]*3+[[(A, 1), (C, bit), (C, bit)], [[A]]]
            return next(g.forecasts(row, g.compile_model(self.heads, a)))
        self.assertEqual(read("same", 1), read("same", 0))
        self.assertEqual(read("amount", 1), read("amount", 0))
        self.assertNotEqual(read("full", 1), read("full", 0))
        self.assertAlmostEqual(read("half", 0), (read("same", 0)+read("full", 0))/2)

    def test_flat_teacher_and_core_full_synchronized(self):
        base = self.heads["full"]["base"]
        h = g.old.compile_model(base, "flat")
        for row in self.test["rows"]:
            ref = g.old.forecasts(row, h)
            alt = g.forecasts(row, g.compile_model(self.heads, "full"))
            for a, b in zip(ref, alt, strict=True):
                self.assertTrue(isclose(a, b, abs_tol=1.e-14, rel_tol=0))

    def test_causal_query_and_history_order(self):
        def stream():
            yield [A]
            raise AssertionError("looked ahead")
        old = [(A, 1), (U, 0), (C, 1), (B, 0), (U, 1)]
        for arm in g.ARMS:
            head = g.compile_model(self.heads, arm)
            q = next(g.forecasts([None]*3+[old, stream()], head))
            swapped = [None]*3+[list(reversed(old)), [(A, 1), (U, 0)]]
            self.assertEqual(q, next(g.forecasts(swapped, head)))

    def test_reject_incomplete_fold_and_bad_ledger(self):
        with self.assertRaises(ValueError):
            g.fit(dict(self.train, rows=self.train["rows"][:1]), "route")
        for field, replacement in (("allow", [1]*4), ("dose", [float("nan")]*8)):
            model = dict(self.heads["route"], **{field:replacement})
            with self.assertRaises(ValueError):
                g.compile_model(model)
        scores = deepcopy(self.scores)
        scores["route"][0] += .01
        with self.assertRaises(ValueError):
            r.compare(self.train, self.test, self.heads, scores)
        model = deepcopy(self.heads)
        model["route"]["allow"][0] = not model["route"]["allow"][0]
        with self.assertRaises(ValueError):
            r.compare(self.train, self.test, model, self.scores)

    def test_mismatch_requires_different_same_school_exact_mass_donor(self):
        rows = self.test["rows"]
        matches = r._donors(rows)
        self.assertEqual(matches[1, 0], 2)
        self.assertEqual(matches[2, 1], 1)
        self.assertNotIn((3, 0), matches)
        other = deepcopy(rows)
        other[2][0] += 1
        self.assertFalse(r._donors(other))

    def test_residual_utility_formula(self):
        for y in (0, 1):
            for dose in (0., .2, 1.):
                q, t = .85, .12
                gain = (y-q)**2-(y-q-dose*(t-q))**2
                self.assertAlmostEqual(gain, dose*(2*(t-q)*(y-q)-dose*(t-q)**2))
