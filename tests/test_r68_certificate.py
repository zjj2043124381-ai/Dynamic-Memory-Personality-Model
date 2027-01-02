"""Independent rational checks of simultaneous prefix feasibility."""
from fractions import Fraction as F
from itertools import permutations, product
from math import log
from random import Random
from unittest import TestCase

from research.round68 import certificate as c
from research.round68 import reserve as r


def exact_paths(probabilities, anchors):
    """Brute-force all binary paths and all prefixes for each reference."""
    worst = F(0)
    for labels in product((0, 1), repeat=len(probabilities)):
        for qs in zip(*anchors):
            total = F(0)
            for p, q, y in zip(probabilities, qs, labels, strict=True):
                total += (F(p)-y)**2-(F(q)-y)**2
                worst = max(worst, total)
    return worst


class BoundsTests(TestCase):
    def test_sorted_minimum_against_all_piecewise_knots(self):
        for row in ((F(1,4),F(2,5),F(3,5)), (F(0),F(0),F(1)), (F(1,3),)*3):
            for triplet in permutations(row):
                rows, d = c._scale([triplet])
                order = sorted(range(3), key=rows[0].__getitem__)
                for w in ((8,0,0),(0,8,0),(0,0,8),(1,7,0),(2,1,5),(3,3,2),(4,0,4)):
                    p = c._point(rows[0], order, w, d//8)
                    independent = c._enumerate(triplet, [F(x,8) for x in w])
                    self.assertEqual(F(p,d), independent)

    def test_equality_at_registered_budget_and_one_exact_epsilon(self):
        # Sum_i d_i(1-d_i) = 1/125 exactly, with center .5 on all events.
        # Floating equality tests here silently conflate two distinct cases.
        half = F(1,2)
        for eps, expected in ((F(0),"feasible"), (F(1,10**20),"impossible")):
            gaps = [F(n,39250) for n in (3,11,23,279)]
            gaps[-1] += eps
            rows = [(half-d, half, half+d) for d in gaps]
            true = exact_paths([half]*4, rows)
            if not eps:
                self.assertEqual(true, F(1,125))
            else:
                self.assertGreater(true, F(1,125))
            proof = c.certify(rows)
            self.assertEqual(proof.verdict, expected)
            self.assertTrue(c.verify(rows, proof))

    def test_crossing_anchor_identities_and_zeros(self):
        q = (F(497,1000), F(1,2), F(503,1000))
        same = [q]*3
        crossed = [q, (q[1],q[2],q[0]), (q[2],q[0],q[1])]
        self.assertEqual(c.certify(same).verdict, "impossible")
        self.assertLessEqual(exact_paths([F(1,2)]*3, crossed), c.B)
        # Same ordered statistics at each query, different account totals.
        for order in permutations(range(3)):
            for rows, outcome in ((same,"impossible"), (crossed,"feasible")):
                rearranged = [tuple(row[i] for i in order) for row in rows[::-1]]
                proof = c.certify(rearranged)
                self.assertEqual(proof.verdict, outcome)
                self.assertTrue(c.verify(rearranged, proof))

    def test_budget_exhaustion_is_unknown(self):
        path = [(.4995,.5,.5005)]*20
        zero = c.certify(path, cells=0)
        self.assertEqual(zero.verdict, "unknown")
        self.assertFalse(c.verify(path, zero))
        known = c.certify(path)
        self.assertEqual(known.verdict, "impossible")
        self.assertTrue(c.verify(path, known))
        self.assertFalse(c.verify(path, known._replace(weights=(0,1,0))))
        self.assertFalse(c.verify(path, known._replace(verdict="feasible")))
        self.assertFalse(c.verify(path, known._replace(weights=(-1,4,3))))
        self.assertEqual(c.certify([(.5,.5,.5)]*20, cells=0).verdict, "feasible")

    def test_independent_replay_of_small_certificates(self):
        rng = Random(6818)
        for _ in range(50):
            path = [tuple(F(rng.randint(493,507),1000) for i in range(3))
                    for _ in range(rng.randint(1,6))]
            proof = c.certify(path)
            self.assertLessEqual(proof.cells, len(path)*c.ROW_LIMIT)
            if proof.verdict != "unknown":
                self.assertTrue(c.verify(path, proof))
        for bad in ([], [[0,0]], [[True,0.,.1]], [[0.,0.,float("nan")]], [[0.,0.,-1.]]):
            with self.assertRaises(ValueError):
                c.certify(bad)

    def test_fixed_outcomes_are_a_weaker_question(self):
        q = [(.1,.5,.9)]
        self.assertTrue(all((.9-1)**2 <= (a-1)**2 for a in q[0]))
        proof = c.certify(q)
        self.assertTrue(c.verify(q, proof))
        self.assertEqual(proof.verdict, "impossible")


class OnlineTests(TestCase):
    def test_floor_rounding_and_all_binary_paths(self):
        qs = [(.5,.499,.501),(.502,.5,.499),(.498,.5,.5),(.5,.501,.499)]
        emitted = []
        budget = (r.BUDGET,)*3
        for q in qs:
            proposed, after = c.causal_step(q, budget)
            self.assertEqual(after, tuple(z-r.charge(proposed,a) for z,a in zip(budget,q)))
            budget = after
            emitted.append(proposed)
        self.assertLessEqual(exact_paths(emitted, qs), c.B)
        self.assertIsNone(c.causal_step((.5,.50001,.5), (0,0,0)))
        self.assertEqual(c.causal_step((.37,)*3,(0,0,0)), (.37,(0,0,0)))

    def test_finite_prefix_does_not_prove_unbounded_service(self):
        query = (.497,.5,.503)
        b = (r.BUDGET,)*3
        self.assertTrue(c.causal_step(query, b))
        for _ in range(2):
            _, b = c.causal_step(query, b)
        self.assertIsNone(c.causal_step(query, b))
        self.assertEqual(c.certify([query]*3).verdict, "impossible")

    def test_two_possible_second_queries_prevent_universal_service(self):
        first = (F(".496"), F(".504"), F(".500"))
        for i in (0,1):
            future = [F(".786"), F(".786"), F(".784")]
            future[i] = F(".800")
            # Knowing both keys, choosing first[i] and then .786 suffices.
            path = [first, future]
            self.assertEqual(exact_paths([first[i], F(".786")], path), c.B)
            # If p1 >= .5 choose i=0. Otherwise choose i=1. The debit of
            # anchor i at step one is at least that attained at p1=.5.
            w = [F(0), F(0), F(".2")]
            w[i] = F(".8")
            p2 = c._enumerate(future, w)
            second = sum(a*c._direct(p2,q) for a,q in zip(w,future))
            bound = w[i]*c._direct(F(".5"),first[i])+second
            self.assertEqual(bound, F(".008256"))
            self.assertGreater(bound, c.B)

    def test_trusted_envelopes_cover_each_hidden_anchor(self):
        b = (r.BUDGET,)*3
        self.assertIsNone(c.envelope_step((.01,.5,.5),(.99,.5,.5),b))
        with self.assertRaises(ValueError):
            c.envelope_step((.5,.5,.5),(.499,.5,.5),b)
        lo, hi = (.498,.499,.5), (.5,.501,.502)
        p, after = c.envelope_step(lo,hi,b)
        for i,(l,h) in enumerate(zip(lo,hi)):
            for q in (l,(l+h)/2,h):
                self.assertLessEqual(c._direct(F(p),F(q)), F(b[i]-after[i],r.SCALE))
        self.assertEqual(c.envelope_step(lo,lo,b), c.causal_step(lo,b))

    def test_independent_unread_anchor_lower_bound(self):
        for k in range(101):
            p = F(k,100)
            hidden = (F(1,100), F(99,100))
            risk = max((p-y)**2-(q-y)**2 for y,q in enumerate(hidden))
            self.assertGreaterEqual(risk, F(2499,10000))
            self.assertGreater(risk, c.B)

    def test_public_report_never_requires_labels(self):
        key = [0,1,-1,0]
        rows = [[1,"hidden","test",[],[[key]]*20]]
        test = dict(rows=rows, schema="r66-frozen-v1", stage="test")
        models = {}
        for arm, n, offset in (("memory",5,.4995), ("logit",5,log(1.)), ("pooled",1,.5005)):
            head = dict(arm=arm, keys=[key], prior=[.5], offset=[offset], beta=[0.]*n, frozen=True)
            models[arm] = dict(arm=arm, fine=head)
        out = c.report(test,models)
        self.assertEqual(out["offline"]["impossible"],1)
        self.assertEqual(out["causal"]["complete"],0)
        self.assertNotIn("hidden", str(out))
        self.assertEqual(c.report(test,models,cells=0)["offline"]["unknown"],1)
        self.assertEqual(out["release"],"BLOCKED")
        with self.assertRaises(ValueError):
            c.report(test,models,cells=-1)
