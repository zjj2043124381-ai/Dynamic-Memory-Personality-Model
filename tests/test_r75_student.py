"""R75 tests. All examples use invented records and anonymous keys."""
import copy
from itertools import permutations
import json
from math import exp, nan
from statistics import fmean
import unittest
from unittest.mock import patch

from dmpm.activation_cost import encode
from research.round66 import anonymous, meter
from research.round75 import student as s


A, B, C, D = [(0, 1, -1, 2), (0, 3, -1, 1), (1, 9, -1, 1), (1, 7, -1, 0)]
E = (0, 51, -1, 0)


def artificial():
    fit = [[i, "p"+str(i), "fit",
            [(A, i % 2), (B, i % 2), (C, i % 2), (D, i % 2)],
            [(A, 1), (B, 0), (C, i % 2), (D, i % 2)]] for i in range(12)]
    rows = [[21, "x", "first", [(A, 1), (A, 0), (B, 1)], [(C, 0), (D, 1), (E, 0)]],
            [22, "y", "recover", [], [(A, 0), (E, 1)]]]
    return (dict(schema=anonymous.SCHEMA, stage="dev", rows=fit),
            dict(schema=anonymous.SCHEMA, stage="validation", rows=rows))


class StudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit, cls.hold = artificial()
        cls.models = s.fit(cls.fit)

    def test_worker_and_lock(self):
        with patch.object(meter, "read", return_value=({"step": 1}, self.fit)):
            lock = meter.train("dummy", engine=s, registration="r75")
        meter._check(s, lock, "r75")
        self.assertEqual(len(s.ARMS), 11)
        self.assertEqual(s.ARMS[0], "known")
        self.assertEqual(set(s.ANCHORS), {"memory", "logit", "pooled"})
        for name in s.ARMS:
            fitted = s.fit(self.fit, name)
            params = s.subset(lock["models"]["1"], name)
            self.assertEqual(encode(fitted), encode(params))
            self.assertEqual(s.losses(self.hold, fitted, name),
                             s.losses(self.hold, json.loads(encode(params)), name))
        with self.assertRaises(ValueError):
            s.subset(self.models, "unknown")

    def test_frozen_invariants(self):
        for arm in s.ARMS:
            core = s.compile_model(self.models, arm)
            row = self.hold["rows"][0]
            base = list(s.forecasts(row, core))
            for changes in permutations(row[3]):
                candidate = [None, object(), "unused", changes, [[k] for k, _ in row[4]]]
                self.assertEqual(list(s.forecasts(candidate, core)), base)
            def stop():
                yield [row[4][0][0]]
                self.fail("peeked at future key or response")
            self.assertEqual(next(s.forecasts([None]*3+[row[3], stop()], core)), base[0])

    def test_joint_projection(self):
        moments = dict(mean=[.5, .5], variance=[.06, .04], shared=.025, rho=[.5, .2], noise=[.19, .21])
        h = [[(2, 2), (1, 0)], [(2, 0), (1, 1)]]
        a, b = s._estimate(h, moments, "student")
        mass0 = 2/1.5+1
        mass1 = 2/1.2+1
        x = (1/1.5-.5)/mass0
        y = (-1/1.2+.5)/mass1
        v0, v1 = .06+.19/mass0, .04+.21/mass1
        det = v0*v1-.025**2
        # Direct inverse of V + observation noise, then multiply by V.
        z0, z1 = (v1*x-.025*y)/det, (v0*y-.025*x)/det
        self.assertAlmostEqual(a, .06*z0+.025*z1)
        self.assertAlmostEqual(b, .025*z0+.04*z1)
        self.assertNotEqual((a, b), s._estimate(h, moments, "iid"))
        self.assertEqual(s._estimate(([], []), moments, "student"), (0., 0.))

    def test_lost_identity(self):
        self.assertEqual(s._group([(A, 1), (A, 0), (B, 1)]),
                         s._group([(B, 0), (B, 1), (A, 1)]))
        mass, resid = s._evidence([(4, 4)], .5, .5)
        self.assertAlmostEqual(mass, 1.6)
        self.assertAlmostEqual(resid, .8)
        self.assertEqual(s._evidence([(1, 1)]*4, .5, .5), (4., 2.))
        self.assertEqual(s._evidence([(4, 4)], .5, 0.), (4., 2.))

    def test_moment_pairs(self):
        h = [[(1, 1), (2, 2)], [(2, 2)]]
        other = [[(1, 0), (2, 0)], [(2, 0)]]
        moments = s._moments([h, other])
        self.assertEqual(moments["mean"], [.5, .5])
        self.assertAlmostEqual(moments["variance"][0], .5/18)
        self.assertEqual(moments["variance"][1], s.FLOOR)
        self.assertAlmostEqual(moments["shared"], s.FLOOR)
        self.assertGreater(moments["rho"][1], 0.)

    def test_cross_transfer_without_same_subject(self):
        row = [None, None, None, [(C, 1), (D, 1)], [[E]]]
        empty = [None, None, None, [], [[E]]]
        def value(x, arm):
            return next(s.forecasts(x, s.compile_model(self.models, arm)))
        self.assertGreater(value(row, "student"), value(empty, "student"))
        self.assertEqual(value(row, "own"), value(empty, "own"))
        self.assertEqual(value(row, "student"), value(row, "known"))

    def test_observed_key_correction(self):
        row = [0, "", "", [], [[A], [B], [E]]]
        known = list(s.forecasts(row, s.compile_model(self.models)))
        student = list(s.forecasts(row, s.compile_model(self.models, "student")))
        self.assertEqual(student[0], student[1])
        self.assertGreater(known[0], known[1])
        self.assertEqual(student[2], known[2])
        # 12 people each supply four targets, effective mass per key=3.
        fitted = s.compile_model(self.models, "student")
        residual = sum((1-next(s.forecasts(r, fitted)))/4 for r in self.fit["rows"])
        self.assertAlmostEqual(known[0]-student[0], residual/(3+4))

    def test_logit_centers(self):
        primary = s.compile_model(self.models, "logit_center")
        raw = s.compile_model(self.models, "logit")
        row = [0, "", "", [(A, 1)], [[B]]]
        self.assertAlmostEqual(next(s.forecasts(row, primary)), next(s.forecasts(row, raw)))
        probe = primary.core
        self.assertAlmostEqual(probe.offsets.get(E), fmean([probe.offsets[A], probe.offsets[B]]))
        self.assertAlmostEqual(probe.prior.get(E), fmean([probe.prior[A], probe.prior[B]]))
        unseen = [0, "", "", [], [[E]]]
        self.assertAlmostEqual(next(s.forecasts(unseen, primary)), 1/(1+exp(-probe.offsets.get(E))))
        self.assertEqual(next(s.forecasts(unseen, raw)), .5)

    def test_joint_safety_witness(self):
        self.assertAlmostEqual(s.conflict(.4, .6), .09)
        self.assertEqual(s.conflict(.6, .4), 0.)
        data = dict(self.hold, rows=[[0, str(y), "first", [], [[A, y]]] for y in (0, 1)])
        def opposed(row, core):
            yield .4 if core.arm == "logit" else .6
        with patch.object(s, "forecasts", opposed):
            evidence = s.witness(data, self.models)
        self.assertEqual(evidence["first_impossible_any_label"], 2)
        self.assertEqual(evidence["same_input"]["observed_failures_lower_bound"], 1)
        with self.assertRaises(ValueError):
            s.conflict(.4, nan)

    def test_domain_exclusion(self):
        catalog = [(0, 1, 23, 2), (1, 9, 31, 1)]
        rows = [[i, i, fold, [[0, 1], [1, 0]], [[0, 1], [1, 1]]]
                for i, fold in enumerate(("fit", "first", "recover"))]
        data = dict(items=catalog, rows=rows)
        train, panel = s._italy(data, (0, 1))
        self.assertEqual(train["rows"][0][3], [[list(C), 0]])
        self.assertEqual(train["rows"][0][4], [[list(C), 1]])
        self.assertEqual(panel["rows"][0][4], [[list(A), 1]])
        self.assertEqual(len(panel["rows"][0][3]), 2)
        for bad in ([[0, 4, "first", [], []]], [[10, 5, "test", [], []]], [[0, 0, "fit", [], []]]):
            with self.assertRaises(ValueError):
                s._italy(dict(data, rows=rows+bad))

    def test_reject_bad_inputs(self):
        for bad in ((0, 3, 9, 1), (True, 3, -1, 1), (2, 0, -1, 0), (0, 0, -1, -2)):
            with self.assertRaises(ValueError):
                s._group([(bad, 0)])
        with self.assertRaises(ValueError):
            s._group([(A, None)])
        with self.assertRaises(ValueError):
            s.fit(self.hold, "known")
        with self.assertRaises(ValueError):
            s.losses(self.fit, self.models)
        with self.assertRaises(ValueError):
            s.fit(dict(self.fit, rows=[]), "student")
        bad = copy.deepcopy(self.models["known"])
        bad["moments"]["shared"] = nan
        with self.assertRaises(ValueError):
            s.compile_model(bad)
        with self.assertRaises(ValueError):
            s.compile_model(self.models["student"], "known")
        bad = copy.deepcopy(self.models["known"])
        bad["offsets"].append(bad["offsets"][0])
        with self.assertRaises(ValueError):
            s.compile_model(bad)
