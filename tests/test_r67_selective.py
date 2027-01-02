"""Synthetic R67 checks. No archived data, process measurements or timers."""
from copy import deepcopy
from importlib.util import find_spec
import json
from statistics import fmean
from unittest import skipUnless, TestCase

from dmpm.activation_cost import encode
from research.round66 import anonymous as m
from research.round67 import selective as s


def packets():
    items = [[0, 1, 0, 0], [0, 1, 2, 0], [0, 1, 3, 1], [0, 1, 5, 1],
             [1, 2, 0, 0], [1, 2, 2, 1], [1, 2, 3, 1], [0, 1, 1, 0],
             [0, 1, 4, 0], [1, 2, 4, 1]]
    dev = dict(items=items, rows=[])
    for i in range(20):
        b, c = i%2, (i//2)%2
        dev["rows"].append([i//2, str(i), "fit", [[0,b],[1,c],[2,b],[4,c],[5,b],[6,c],[7,1]],
                            [[0,b],[1,b],[2,c],[3,c],[4,1-c],[6,b],[8,0]]])
    test = dict(items=items, rows=[])
    for j, old in enumerate(([], [[0,1]], [[0,1],[1,0],[2,1],[4,1]],
                             [[0,1],[1,1],[2,1],[3,0],[4,0],[5,1]],
                             [[0,0],[1,1],[3,0],[4,1],[6,0]])):
        test["rows"].append([1, "pupil-"+str(j), "test", old, [[7,0],[8,1],[9,1]]])
    return dev, test


class OnePass:
    def __init__(self, values):
        self.values = values
        self.used = False

    def __iter__(self):
        if self.used:
            raise AssertionError("duplicate traversal")
        self.used = True
        return iter(self.values)


class NoAnswer:
    def __init__(self, k):
        self.k = k

    def __getitem__(self, i):
        if i:
            raise AssertionError("hidden label accessed")
        return self.k


K = [0, 2, -1, 0]
L = [0, 2, -1, 1]


def custom(arm, delta=0.):
    h = dict(arm="memory", keys=[K,L], beta=[0.,0.,0.,0.,1.],
             offset=[.5, .5+delta], prior=[.5,.5], frozen=True)
    return s.compile_model(dict(arm=arm, fine=h), arm)


class RuleTests(TestCase):
    def score(self, head, sequence, length=5, key=K):
        history = [[K,y] for y in sequence] + [[L,1]]*(length-len(sequence))
        return next(s.forecasts([None]*3+[history, [NoAnswer(key)]], head))

    def test_threshold_conflict_and_short_boundary(self):
        head = custom("selective")
        self.assertEqual(self.score(head, [1], 4), self.score(custom("memory"), [1], 4))
        self.assertAlmostEqual(self.score(head, [1]), .5+.5/3-.004)
        self.assertAlmostEqual(self.score(head, [1,1]), .75)
        self.assertAlmostEqual(self.score(head, [0,0]), .25)
        self.assertAlmostEqual(self.score(head, [1,1,0]), .6-.004)
        self.assertAlmostEqual(self.score(head, [0,0,1]), .4+.004)
        self.assertAlmostEqual(self.score(head, [1,0]), .5)

    def test_both_directions_shared_cap_and_unsupported_key(self):
        up = custom("selective", .2)
        down = custom("selective", -.2)
        self.assertAlmostEqual(self.score(up, []), .504)
        self.assertAlmostEqual(self.score(down, []), .496)
        self.assertAlmostEqual(self.score(up, [0]), .5-.5/3+.004)
        self.assertAlmostEqual(self.score(down, [1]), .5+.5/3-.004)
        self.assertAlmostEqual(self.score(up, [], key=[3,4,-1,0]), .5)
        with self.assertRaises(ValueError):
            self.score(up, [], key=[0,2,9,0])

    def test_no_prior_and_future_label_or_position(self):
        def stream():
            yield NoAnswer(K)
            raise AssertionError("future observation requested")
        row = [None, None, None, OnePass([(L, 1)]*5), stream()]
        self.assertEqual(next(s.forecasts(row, custom("selective", .2))), .504)


@skipUnless(find_spec("numpy"), "R66 and R67 regression need numpy")
class ReproductionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev, cls.test = packets()
        cls.private = s.prepare(cls.test, "test")
        cls.model = s.fit(cls.dev)
        cls.original = m.fit(cls.dev)

    def test_refit_and_payload_compatibility(self):
        projected = s.prepare(self.dev, "dev")
        for arm in s.ARMS:
            isolated = s.fit(projected, arm)
            self.assertEqual(encode(s.subset(self.model, arm)), encode(isolated))
            self.assertEqual(s.losses(self.test, self.model, arm),
                             s.losses(self.private, json.loads(encode(isolated)), arm))
            self.assertEqual("coarse" in isolated, arm in s.MIX)
        for arm in ("memory", "logit", "pooled"):
            self.assertEqual(s.losses(self.test, self.model, arm),
                             m.losses(self.test, self.original, arm))
        with self.assertRaises(ValueError):
            s.fit(self.test)
        with self.assertRaises(ValueError):
            s.fit(self.dev, "wrong")
        with self.assertRaises(ValueError):
            s.compile_model(self.model["memory"], "sparse")

    def test_fixed_mixture_and_masked_r66_exact(self):
        def coarsen(raw):
            return dict(raw, items=[[x[0],x[1],x[2],0] for x in raw["items"]])
        broad = m.fit(coarsen(self.dev), "memory")
        self.assertEqual(self.model["mix"]["coarse"], broad)
        teacher = m.compile_model(broad)
        fine = m.compile_model(self.original)
        original = self.original["memory"]
        mask = m.compile_model(dict(original, beta=original["beta"][:-1]+[0.]))
        ref = m.prepare(coarsen(self.test), "test")
        for row, reduced in zip(self.private["rows"], ref["rows"], strict=True):
            old = list(m.forecasts(row, fine))
            new = list(m.forecasts(reduced, teacher))
            fixed = [(.5*u+.5*v) for u,v in zip(old,new,strict=True)]
            self.assertEqual(list(s.forecasts(row, s.compile_model(self.model,"mix"))), fixed)
            self.assertEqual(list(s.forecasts(row, s.compile_model(self.model,"off"))),
                             list(m.forecasts(row, mask)))

    def test_order_blind_and_one_pass(self):
        for arm in s.ARMS:
            cc = s.compile_model(self.model, arm)
            for row in self.private["rows"]:
                expected = list(s.forecasts(row, cc))
                hidden = [NoAnswer(k) for k,_ in row[4]]
                blind = [None]*3+[OnePass(row[3][::-1]),OnePass(hidden)]
                self.assertEqual(list(s.forecasts(blind, cc)), expected)
                self.assertEqual(expected[0], expected[1])
                def stream():
                    yield hidden[0]
                    raise AssertionError("target lookahead")
                self.assertEqual(next(s.forecasts([None]*3+[row[3],stream()],cc)), expected[0])

    def test_unavailable_training_labels(self):
        raw = deepcopy(self.dev)
        for row in raw["rows"]:
            row[3][-1] = NoAnswer(7)
            row[4][-1] = NoAnswer(8)
        raw["rows"].append([89,"hidden","recover",None,None])
        self.assertEqual(s.fit(raw), self.model)
        self.assertEqual(encode(self.model), encode(s.fit(self.dev)))

    def test_paired_diagnostics_and_bounds(self):
        report = s.report(self.test, self.model)
        self.assertEqual((report["status"], report["release"]), ("PARTIAL","BLOCKED"))
        self.assertFalse(report["process_cost_tested"])
        self.assertNotIn(b"pupil-", encode(report))
        self.assertLessEqual(report["max_move"], .004+1e-15)
        tables = report["panels"]
        self.assertEqual(sum(report["directions"].values()), 15)
        self.assertEqual(sum(tables[x]["forecasts"] for x in ("none","single","agree","conflict")), 15)
        self.assertEqual(tables["short"]["people"], 3)
        self.assertEqual(tables["cold"]["people"], 1)
        self.assertGreater(tables["conflict"]["people"], 0)
        self.assertGreater(tables["agree"]["people"], 0)
        for arm in ("memory","sparse","shift","mix_cap"):
            self.assertEqual(tables["short"]["contrasts"][arm]["tied"], 3)
        for arm in s.ARMS[1:]:
            expected = fmean(s.losses(self.test, self.model, arm))-fmean(s.losses(self.test, self.model))
            self.assertAlmostEqual(tables["all"]["contrasts"][arm]["gain"], expected)
