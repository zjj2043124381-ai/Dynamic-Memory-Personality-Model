"""Exact implementation controls. Offline synthetic inputs only."""
from copy import deepcopy
from fractions import Fraction
from importlib.util import find_spec
from itertools import permutations, product
import json
from math import ceil, nextafter
from random import Random
from unittest import TestCase, skipUnless

from dmpm.activation_cost import encode
from research.round66 import anonymous as m
from research.round68 import reserve as r
from research.round71 import fused as f


A, B, C, U = [(0,1,-1,j) for j in range(4)]


def line(prior, targets):
    return [None,None,"test",prior,targets]


def model(arm):
    name = arm if arm in ("pooled","subject","logit") else "memory"
    beta = [.1,.23,-.13,.4,.17][:m.READS[name]]
    head = dict(arm=name, keys=[A,B,C], prior=[.5,.2,.9],
                offset=[.5,.65,.1], beta=beta, frozen=True)
    out = dict(arm=arm,fine=head)
    if arm == "mix_cap":
        out["coarse"] = dict(arm="memory", keys=[A], prior=[.4],
                             offset=[.58], beta=beta, frozen=True)
    return out


def describe(values):
    return [float(v).hex() for v in values]


class OnePass:
    def __init__(self, values):
        self.values = values
        self.started = False

    def __iter__(self):
        if self.started:
            raise AssertionError("read a second time")
        self.started = True
        return iter(self.values)


class Hidden:
    def __init__(self,key):
        self.key = key

    def __getitem__(self,i):
        if i != 0:
            raise AssertionError("answer read")
        return self.key


class FusedTests(TestCase):
    def test_one_pass_no_later_key_or_answer(self):
        def items():
            yield Hidden(U)
            yield Hidden(B)
            raise AssertionError("read beyond current query")
        for arm in f.ARMS:
            row = line(OnePass([(A,1)]*7),items())
            head = f.compile_model(model(arm),arm)
            seen = f.forecasts(row,head)
            self.assertTrue(0 < next(seen) < 1)
            self.assertTrue(0 < next(seen) < 1)
            self.assertTrue(row[3].started)

    def test_zero_four_and_unsupported_keys(self):
        raw = [(U,0),(U,1),(U,0)]+[(B,1)]*2
        for prior, key in (([],A),(raw[:4],A),(raw,U)):
            q = f.bind(prior,f.compile_model(model("memory"),"memory")).predict(key)
            for arm in ("fixed","reserve"):
                a = f.bind(prior,f.compile_model(model(arm),arm))
                self.assertEqual(a.predict(key),q)
                self.assertEqual(a.balance,r.BUDGET)
        q = f.bind(raw,f.compile_model(model("reserve"))).predict(U)
        self.assertNotEqual(q,f.bind(raw,f.compile_model(model("selective"),"selective")).predict(U))

    def test_memo_reprices_each_move_with_balances(self):
        for arm in ("fixed","reserve"):
            x = model(arm)
            h = x["fine"]
            h["offset"] = [.5,.6,.7]
            h["beta"] = [0.]*5
            bound = f.compile_model(x,arm)
            past = [(A,1)]*6
            state = f.bind(past,bound)
            expected = list(r.forecasts(line(past,[[A]]*200),r.compile_model(x,arm)))
            values = []
            spent = 0
            for i in range(200):
                value = state.predict(A)
                values.append(value)
                fee = ceil(10**15 * max((Fraction(value)-y)**2-(Fraction(.5)-y)**2
                                        for y in (0,1)))
                if arm=="fixed":
                    self.assertLessEqual(fee,r.FIXED)
                spent += fee
                self.assertEqual(state.balance,r.BUDGET-spent)
                self.assertGreaterEqual(state.balance,0)
            self.assertEqual(describe(values),describe(expected))
            self.assertGreater(values[0],values[-1])
            self.assertEqual(values[0],f.bind(past,bound).predict(A))

    def test_partial_and_full_debit_reuse_around_exact_boundary(self):
        # Full moves must be recharged after a partial move has used the cap.
        for arm in ("reserve","fixed"):
            for amount in (1.,.13,.002,-.005,nextafter(0.,1.)):
                x = model(arm)
                x["fine"]["offset"] = [.5,.5+amount,.5+amount]
                x["fine"]["beta"] = [0.]*5
                row = line([(A,1)]*6,[[A],[B],[A],[A],[C]]*32)
                self.assertEqual(describe(f.forecasts(row,f.compile_model(x,arm))),
                                 describe(r.forecasts(row,r.compile_model(x,arm))))

    def test_many_aliases_bound_memo_and_ignore_unused_dictionary(self):
        for arm in f.ARMS:
            x = model(arm)
            head = x["fine"]
            for i in range(100):
                head["keys"].append((10**10+i,0,-1,5))
                head["prior"].append(.5)
                head["offset"].append(.75)
            a = f.bind([(A,1)]*6,f.compile_model(x,arm))
            self.assertLessEqual(len(a.fine.exact),1)
            reference = r.compile_model(x,arm)
            keys = [[(10**10+i,0,-1,5)] for i in range(200)] + [[A]]*5
            self.assertEqual(describe(a.predict(k[0]) for k in keys),
                             describe(r.forecasts(line([(A,1)]*6,keys),reference)))
            self.assertLessEqual(len(a.memo),f.MEMO)

    def test_merged_counts_before_residuals_and_sparse_heads(self):
        past = [(C,1),(A,0),(C,0),(B,0)]
        for arm in f.ARMS:
            head = f.compile_model(model(arm),arm)
            reference = r.compile_model(model(arm),arm)
            expected = list(r.forecasts(line(past,[[C],[U]]),reference))
            for ordering in permutations(past):
                a = f.bind(ordering,head)
                self.assertEqual([a.predict(C),a.predict(U)],expected)
                if arm in ("pooled","subject"):
                    self.assertFalse(a.fine.exact or a.fine.cognitive or a.fine.domain)
                if arm=="pooled":
                    self.assertFalse(a.fine.subject)
            self.assertEqual(f._counts(past)[C],[2,1])

    def test_random_clipping_and_nontrivial_unknown_channels(self):
        rng = Random(71019)
        keys = (A,B,C,U,(9,9,-1,1),(1,7,-1,23))
        for arm,n in product(f.ARMS,(0,1,4,5,7,33,121)):
            raw = model(arm)
            for _ in range(4):
                h = raw["fine"]
                h["offset"] = [rng.uniform(-2,2) for _ in h["offset"]]
                h["beta"] = [rng.uniform(-3,3) for _ in h["beta"]]
                row = line([(rng.choice(keys),rng.randrange(2)) for _ in range(n)],
                           [[rng.choice(keys)] for _ in range(53)])
                self.assertEqual(describe(r.forecasts(row,r.compile_model(raw,arm))),
                                 describe(f.forecasts(row,f.compile_model(raw,arm))))

    def test_shortcuts_do_not_accept_sentinels_as_history(self):
        for k in ((0,0,9,0),(-1,2,-1,3),(0,0,-1,True),(1,)):
            with self.assertRaises(ValueError):
                f.bind([(k,1)],f.compile_model(model("reserve")))
            with self.assertRaises(ValueError):
                f.bind([],f.compile_model(model("reserve"))).predict(k)
        for y in (None,True,2,.0):
            with self.assertRaises(ValueError):
                f.bind([(A,y)],f.compile_model(model("reserve")))
        with self.assertRaises(ValueError):
            f.compile_model(model("fixed"))
        with self.assertRaises(ValueError):
            f.losses(dict(schema=m.SCHEMA,stage="dev",rows=[]),model("reserve"))

    @skipUnless(find_spec("numpy"),"numpy required for R66 fitting")
    def test_fit_model_and_r54_vectors_exact_with_coarse_merge(self):
        pool = [A,B,C,(1,2,-1,2),(1,2,-1,3)]
        rng = Random(71017)
        dev = dict(schema=m.SCHEMA,stage="dev",rows=[])
        for i in range(18):
            old = [[rng.choice(pool),rng.randrange(2)] for _ in range(i)]
            obs = [[rng.choice(pool),rng.randrange(2)] for _ in range(i%7)]
            dev["rows"].append([i,str(i),"fit",old,obs])
        before = deepcopy(dev)
        ref = r.fit(dev)
        result = f.fit(dev)
        self.assertEqual(before,dev)
        self.assertEqual(encode(result),encode(ref))
        packet = dict(schema=m.SCHEMA,stage="test",rows=[
            line([(A,0),(C,0),(C,1)]*i,[[U,0],[C,1],[A,1]]*5) for i in range(15)])
        for arm in f.ARMS:
            one = json.loads(encode(f.subset(result,arm)))
            self.assertEqual(encode(one),encode(f.fit(dev,arm)))
            expected = r.losses(packet,ref,arm)
            self.assertEqual(encode(f.losses(packet,one,arm)),encode(expected))
            self.assertEqual(encode(f.losses(packet,result,arm)),encode(expected))
