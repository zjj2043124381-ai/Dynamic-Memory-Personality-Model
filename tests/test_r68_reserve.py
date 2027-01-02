"""R68. Synthetic paths only. Independent rational and enumeration checks."""
from fractions import Fraction as F
from importlib.util import find_spec
from itertools import permutations, product
import json
from math import ceil, fsum, nextafter
from random import Random
from statistics import fmean
from unittest import TestCase, skipUnless

from dmpm.activation_cost import encode
from research.round66 import anonymous as m
from research.round67 import selective as s
from research.round68 import reserve as r


def precise(p, q, label):
    return (F(p)-label)**2-(F(q)-label)**2


class AccountTests(TestCase):
    def test_charge_exact_for_both_directions(self):
        for p, q in product((0., .01, .2, .25, .5, .501, .99, 1.), repeat=2):
            worst = max(precise(p, q, 0), precise(p, q, 1))
            self.assertEqual(r.charge(p, q), ceil(worst*10**15))
        self.assertEqual(r.charge(.75, .5), 312500000000000)
        self.assertEqual(r.charge(.25, .5), 312500000000000)

    def test_all_labels_each_prefix(self):
        qs = [.31, .77, .51, .23, .98, .06]
        target = [.33, .765, .65, .19, .96, .12]
        for fixed in (False, True):
            remaining, used = r.BUDGET, []
            for q, p in zip(qs, target, strict=True):
                chosen, after = r.admit(q, p, remaining, fixed=fixed)
                self.assertEqual(remaining-after, r.charge(chosen, q))
                self.assertLessEqual(remaining-after, r.FIXED if fixed else remaining)
                self.assertTrue(min(p, q) <= chosen <= max(p, q))
                used.append(chosen)
                remaining = after
            for labels in product((0, 1), repeat=len(qs)):
                total = F(0)
                for p, q, y in zip(used, qs, labels, strict=True):
                    total += precise(p, q, y)
                    self.assertLessEqual(total, F(1,125))

    def test_zero_tiny_and_longer_than_twenty(self):
        for q in (0., .01, .1, .5, .99, 1.):
            for p in (0., .01, .99, 1., q, nextafter(q, .5)):
                for b in (0,1,2,r.BUDGET-1):
                    z, after = r.admit(q, p, b)
                    self.assertEqual(b-r.charge(z, q), after)
                    self.assertGreaterEqual(after, 0)
                    if not b:
                        self.assertEqual(z, q)
        remaining = r.BUDGET
        for _ in range(1000):
            z, remaining = r.admit(.5, .504, remaining, fixed=True)
        self.assertEqual(z, .5)
        self.assertLessEqual(remaining, 1)
        for invalid in (-1, True, 0., r.BUDGET+1):
            with self.assertRaises(ValueError):
                r.admit(.5, .51, invalid)
        for invalid in (-.1, True, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                r.charge(.5, invalid)

    def test_joint_certificate(self):
        cert = r.certificate([(.48,.52,.50)])
        self.assertTrue(cert["first_impossible"])
        self.assertAlmostEqual(cert["lower"], .25-.48**2)
        self.assertAlmostEqual(cert["lower"], cert["upper"])
        cert = r.certificate([(.497, .503, .50)]*3)
        self.assertTrue(cert["impossible"])
        self.assertFalse(cert["step_impossible"])
        self.assertFalse(cert["unknown"])
        self.assertGreater(cert["lower"], .008)
        self.assertTrue(r.certificate([(.5,.5,.5)]*100)["feasible"])
        for bad in ([], [[.1]], [(0.,1.,2.)]):
            with self.assertRaises(ValueError):
                r.certificate(bad)

    def test_joint_bounds_by_independent_grid_search(self):
        # The lower bound cannot exceed the best on any grid of all paths.
        # Verify the upper witness separately by enumerating all labels.
        anchors = [(.488,.51,.499), (.49,.482,.504)]
        result = r.certificate(anchors)
        def worst(path):
            return max(fsum((p-y)**2-(q-y)**2 for p,q,y in zip(path,axis,labels))
                       for axis in zip(*anchors) for labels in product((0,1), repeat=2))
        grid = [i/1000 for i in range(480,522,2)]
        best = min(worst(seq) for seq in product(grid,repeat=2))
        centers = [(1+min(q)**2-(1-max(q))**2)/2 for q in anchors]
        self.assertAlmostEqual(result["upper"], worst(centers))
        self.assertLessEqual(result["lower"], best+1e-15)

    def test_lookup_can_overspend(self):
        table = r._table()
        # Round to a positive allowance even though fewer ticks are left.
        allowance = r.BUDGET//100
        nearest, _ = r._lookup(.5,.504,allowance,table,checked=False)
        safe, balance = r._lookup(.5,.504,allowance,table,checked=True)
        self.assertGreater(r.charge(nearest,.5), allowance)
        self.assertEqual(allowance-r.charge(safe,.5), balance)
        self.assertGreaterEqual(balance, 0)

    def test_signed_permutation_and_exact_mean(self):
        q = [.8,.4,.5,.2]
        p = [.799,.4,.503,.201]
        y = [1,0,0,1]
        permuted, value = r._shuffled(q,p,y,Random(42))
        deltas = [a-b for a,b in zip(p,q)]
        moved = [a-b for a,b in zip(permuted,q)]
        for old, new in zip(sorted(deltas), sorted(moved)):
            self.assertAlmostEqual(old, new)
        exact = [fmean((x+d-z)**2 for x,d,z in zip(q,dose,y))
                 for dose in permutations(deltas)]
        self.assertAlmostEqual(value, fmean(exact))


K = [0, 1,-1, 0]
L = [0, 1,-1, 1]
U = [0, 1,-1, 2]


def model(arm):
    return dict(arm=arm, fine=dict(arm="memory", keys=[K,L], prior=[.5,.5], offset=[.5,.6],
                                 beta=[0.,0.,0.,0.,.1], frozen=True))


class Hidden:
    def __init__(self, key):
        self.key = key

    def __getitem__(self, i):
        if i:
            raise AssertionError("hidden feedback")
        return self.key


class EngineTests(TestCase):
    def test_no_hidden_lookahead_and_reset_per_pupil(self):
        core = r.compile_model(model("reserve"))
        history = [[L,1]]*6
        def queries():
            yield Hidden(K)
            yield Hidden(K)
            yield Hidden(K)
            raise AssertionError("unexpected next key")
        row = [None]*3+[history,queries()]
        path = r.forecasts(row,core)
        first = next(path)
        self.assertEqual(first, .504)
        self.assertLess(next(path), first)
        self.assertEqual(next(path), .5)
        self.assertEqual(next(r.forecasts([None]*3+[history,queries()],core)),first)

    def test_no_prototype_and_short_history_fallback(self):
        for history, key in (([[L,1]]*4,K), ([[L,1]]*6+[[U,0]],U)):
            row = [None]*3+[history,[Hidden(key)]]
            q = next(r.forecasts(row,r.compile_model(model("memory"),"memory")))
            for arm in ("reserve", "fixed"):
                value = next(r.forecasts(row,r.compile_model(model(arm),arm)))
                self.assertEqual(value,q)
        # A residual update on a history-only key would otherwise be allowed.
        self.assertNotEqual(q,next(r.forecasts(row,r.compile_model(model("selective"),"selective"))))

    @skipUnless(find_spec("numpy"), "R66 regressions need numpy")
    def test_r54_contract_and_stable_controls(self):
        dev = dict(schema=m.SCHEMA, stage="dev", rows=[
            [i,"t"+str(i),"fit",[[K,i%2],[L,(i//2)%2]], [[K,i%2],[L,(i//3)%2]]]
            for i in range(12)])
        sample = dict(schema=m.SCHEMA,stage="test",rows=[
            [3, "anon"+str(i), "test", [[L,i%2]]*i,[[K,i%2],[U,1],[L,0]]]
            for i in range(9)])
        fitted = r.fit(dev)
        for name in r.ARMS:
            one = json.loads(encode(r.subset(fitted,name)))
            self.assertEqual(one,r.fit(dev,name))
            self.assertEqual(r.losses(sample, one, name),r.losses(sample,fitted,name))
            if name in ("memory","selective","logit","pooled","mix_cap"):
                prior = s.losses(sample,s.fit(dev,name),name)
                self.assertEqual(r.losses(sample, one, name),prior)
            if name == "subject":
                self.assertEqual(r.losses(sample, one, name),m.losses(sample,m.fit(dev,name),name))
        result = r.report(sample, fitted)
        self.assertEqual(result["unsupported"], 9)
        self.assertEqual(result["people"], 9)
        self.assertEqual(result["release"],"BLOCKED")
        self.assertNotIn(b"anon0",encode(result))
        cert = result["all_labels_certificate"]
        self.assertEqual(cert["feasible"]+cert["impossible"]+cert["unknown"], 9)
        for arm in ("reserve","fixed","checked"):
            self.assertEqual(result["worst_label_over_budget_people"][arm],0)
        with self.assertRaises(ValueError):
            r.fit(sample,"memory")
        with self.assertRaises(ValueError):
            r.compile_model(fitted["memory"])
