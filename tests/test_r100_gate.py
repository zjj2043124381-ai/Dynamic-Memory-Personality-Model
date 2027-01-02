"""R100 tests. Generated fixtures only. No TIMSS inputs."""
import unittest

import numpy as np

from research.round89.data import Data
from research.round100 import audit, engine, replay


def batch():
    gen = np.random.default_rng(100001)
    people = np.arange(165)
    schools = people//3
    who = np.repeat(people, 12)
    family = np.tile(np.arange(12), len(people))
    old = np.repeat(people, 8)
    seen = np.tile([12, 13, 14, 15, 16, 17, 18, 18], len(people))
    p = gen.uniform(.15, .85, size=len(people))
    y = (gen.random(len(who)) < p[who]).astype(int)
    z = (gen.random(len(old)) < p[old]).astype(int)
    graph = {i: {i, (i+6) % 12, 12+i % 6} for i in range(12)}
    d = Data(schools, np.array(["X"]*len(people)), schools % 5, who, family,
             family % 2, family % 6, family % 6, y, old, seen, seen % 2, z,
             np.ones(len(who), bool))
    return d, graph


class Incremental(unittest.TestCase):
    def test_disjoint_roles(self):
        d, graph = batch()
        (fit, cal, test), omit = engine.split(d, graph, 0, 2, True)
        self.assertEqual(omit, {0, 6, 12})
        for a, b in ((fit, cal), (fit, test), (cal, test)):
            self.assertFalse(set(d.family[a]) & set(d.family[b]))
            self.assertFalse(set(d.schools[d.people[a]]) & set(d.schools[d.people[b]]))
        graph[0] = {0}
        with self.assertRaisesRegex(ValueError, "alias"):
            engine.split(d, graph, 0, 2, True)

    def test_no_held_signal(self):
        d, graph = batch()
        (fit, cal, test), omit = engine.split(d, graph, 0, 2, True)
        y = d.labels.copy()
        y[(d.folds[d.people] == 2) | np.isin(d.family, list(omit))] ^= 1
        z = np.where(np.isin(d.h_family, list(omit)), 1-d.h_labels, d.h_labels)
        a = engine.predict(d, graph, True)
        b = engine.predict(d._replace(labels=y, h_labels=z), graph, True)
        for row in ("pred", "chosen"):
            for name in a[row]:
                np.testing.assert_array_equal(a[row][name][test], b[row][name][test])
        np.testing.assert_array_equal(a["estimates"][test], b["estimates"][test])

    def test_frozen_teacher(self):
        d, graph = batch()
        (_, cal, test), _ = engine.split(d, graph, 0, 2, True)
        y = d.labels.copy()
        y[cal] ^= 1
        a = engine.predict(d, graph, True)
        b = engine.predict(d._replace(labels=y), graph, True)
        for name in engine.STATIC:
            np.testing.assert_array_equal(a["pred"][name][test], b["pred"][name][test])
        self.assertGreater(abs(a["estimates"][test]-b["estimates"][test]).max(), 1.e-6)

    def test_gated_read_only(self):
        class Sealed:
            def __getitem__(self, keys):
                np.testing.assert_array_equal(keys, np.array([2, 4]))
                return np.ones(2)
        s = np.array([0, 0, 1, 1, 1])
        view = engine.Visible(np.full(5, .5), s, None, None)
        preds = engine.open_read(view, np.arange(5), np.zeros(5), Sealed(), np.zeros(2),
                                 np.array([1., 0.]), np.array([0., 1.]), np.array([2, 4]))
        self.assertTrue((preds[[2, 4]] > .7).all())
        self.assertTrue((preds[[0, 1, 3]] == .5).all())

    def test_mass_and_sidecar(self):
        p = np.array([.4, .4, .6, .6])
        v = engine.Visible(p, np.zeros(4, int), np.array([3, 5, 3, 5]), np.array([0, 0, 0, 0]))
        a = engine.groups(v, "trace")
        b = engine.groups(v, "volume")
        self.assertEqual(a[0], a[1])
        self.assertEqual(b[0], b[2])
        self.assertEqual(len(np.unique(engine.groups(v))), 4)
        with self.assertRaises(ValueError):
            engine.groups(v, "blind")

    def test_incidence_and_severity(self):
        p = np.array([.4, .5, .6, .7, .4])
        q = np.array([.6, .4, .9, .2, .4])
        y = np.array([1, 0, 0, 1, 1])
        v = engine.Visible(p, None, None, None)
        metrics = engine.evidence(v, q, y)
        np.testing.assert_allclose(engine.joint(metrics, 0), (p-y)**2-(q-y)**2)
        np.testing.assert_array_equal(metrics[:, [0, 1, 4, 5]].sum(0), [2, 1, 2, 1])
        self.assertAlmostEqual(audit.law(metrics.mean(0), 0)["mean_harm_if_wrong"], .45)
        self.assertEqual(metrics[-1].sum(), 0.)
        with self.assertRaises(ValueError):
            engine.evidence(v, q, np.full(5, np.nan))

    def test_quota_and_random_baseline(self):
        d, graph = batch()
        r = engine.predict(d, graph, False)
        for take in r["chosen"].values():
            self.assertEqual(take.sum(), 60*6)
            np.testing.assert_allclose(audit.equal_reads(d, take), r["chance"])
        self.assertEqual(audit.ledger(r)["lane_bytes"]["joint"], 4*len(d.people)+720)
        self.assertEqual(audit.ledger(r)["lane_bytes"]["trace"], 2*len(d.people)+720)

    def test_same_rates_opposite_net(self):
        a, b = audit.witness()
        self.assertEqual(a["wrong"], b["wrong"])
        self.assertEqual(a["movement"], b["movement"])
        self.assertAlmostEqual(a["value"], .03995)
        self.assertAlmostEqual(b["value"], -.05005)

    def test_replay(self):
        d, graph = batch()
        for strict in (True, False):
            out = audit.profile(d, graph, strict)
            self.assertEqual(out["replay"]["events"], len(d.people))
            self.assertLess(out["replay"]["max_error"], 1.e-10)
            self.assertNotIn("random_expected", out["tail5"])
            self.assertFalse(out["accounting"]["strict_cost"])
            self.assertEqual(out["forecast"]["joint"]["reads"], 360)

    def test_replay_rejects_modified_moments(self):
        d, graph = batch()
        check = replay.Check(d)
        def corrupt(*args):
            args[10]["both"][0, 0] += .5
            check(*args)
        with self.assertRaisesRegex(ArithmeticError, "independent replay"):
            engine.predict(d, graph, True, corrupt)

    def test_invisible_when_underpowered(self):
        d, _ = batch()
        mask = d.people == 1
        loss = {a: np.full(len(mask), .25) for a in ("joint", "stop")}
        r = audit.support(d, loss, {"a": mask, "b": ~mask})
        self.assertNotIn("brier", r["b"])
