"""R92 crossed-fold, dose, counterexample and replay tests. No source files."""
import unittest

import numpy as np

from research.round89.data import Data
from research.round92 import permission as p, audit, replay


def fixture():
    rng = np.random.default_rng(92001)
    ids = np.arange(120)
    schools = ids//3
    who = np.repeat(ids, 12)
    fam = np.tile(np.arange(12), len(ids))
    old = np.repeat(ids, 6)
    history = np.tile([12, 13, 14, 14, 15, 16], len(ids))
    graph = {i: {i, (i+6) % 12, i % 4+12} for i in range(12)}
    mood = (ids % 5)/10+.3
    y = (rng.random(len(who)) < mood[who]).astype(int)
    h = (rng.random(len(old)) < mood[old]).astype(int)
    frame = Data(schools, np.array(["XX"]*len(ids)), schools % 5, who, fam,
                 fam % 2, fam % 6, fam % 6, y, old, history, history % 2, h,
                 np.ones(len(who), bool))
    return frame, graph


def active():
    d, _ = fixture()
    n = len(d.people)
    y, z = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    q = np.full(n, .6)
    sign = np.ones(n)
    return d, dict(own=q, amount=q, q=q, neutral=q, full=q+.05, sign=sign, wrong=-sign,
                   allow_a=y.copy(), allow_b=y.copy(), known=y.copy(), conflict=z, short=z)


class Permission(unittest.TestCase):
    def test_partitions(self):
        d, edges = fixture()
        groups = p.partition(d, edges, 1, 0)
        for i, a in enumerate(groups):
            for b in groups[:i]:
                self.assertFalse(set(d.schools[d.people[a]]) & set(d.schools[d.people[b]]))
                self.assertFalse(set(d.family[a]) & set(d.family[b]))
            if i < 3:
                self.assertFalse(set(d.family[a]) & edges[0])
        with self.assertRaises(ValueError):
            p.partition(d, {0: set(range(12))}, 0, 0)

    def test_holdout_leakage(self):
        d, g = fixture()
        x = p.history(d, g[0])
        raw = p.evidence(d, g, 1, 0, p.matrix(d, x), x[0])
        altered = d._replace(labels=np.where((d.folds[d.people] == 1) | (d.family % 6 == 0),
                                             1-d.labels, d.labels),
                             h_labels=np.where(d.h_family == 12, 1-d.h_labels, d.h_labels))
        y = p.history(altered, g[0])
        repeat = p.evidence(altered, g, 1, 0, p.matrix(altered, y), y[0])
        for k in raw[1]:
            np.testing.assert_array_equal(raw[1][k], repeat[1][k])
        for k in raw[3]:
            np.testing.assert_array_equal(raw[3][k], repeat[3][k])

    def test_two_independent_calibration_folds(self):
        d, g = fixture()
        e = p.history(d, g[0])
        x = p.matrix(d, e)
        raw = p.evidence(d, g, 1, 0, x, e[0])
        for code, keep in ((1, "allow_b"), (2, "allow_a")):
            changed = d.labels.copy()
            ids = p.partition(d, g, 1, 0)[code]
            changed[ids] = 1-changed[ids]
            alt = p.evidence(d._replace(labels=changed), g, 1, 0, x, e[0])
            np.testing.assert_array_equal(raw[1][keep], alt[1][keep])
            np.testing.assert_array_equal(raw[1]["q"], alt[1]["q"])

    def test_both_signs_must_pay(self):
        # First verify the direction of risk at a single state.
        q, direction, y = .8, 1., .6
        personal = (q+p.SIZE*direction-y)**2+p.FEE
        self.assertGreater(personal, (q-y)**2)
        # At one state the wrong-sign alternative improves while personal fails.
        self.assertGreater(personal, (q-p.SIZE*direction-y)**2+p.FEE)
        # Across two, a shared error and a rare disagreement can reverse the rank.
        q = np.array([.9, .5])
        y = np.array([0., 1.])
        own = np.mean((q+p.SIZE-y)**2+p.FEE)
        wrong = np.mean((q+p.SIZE*np.array([1., -1.])-y)**2+p.FEE)
        self.assertLess(own, wrong)
        self.assertGreater(own, np.mean((q-y)**2))

    def test_threshold(self):
        who = np.arange(12)
        c = np.zeros(12, dtype=int)
        use = np.ones(12, dtype=bool)
        win = np.ones(12)
        for area, families, outcome, expected in (
                (who, who % 2, win, True), (who, c, win, False),
                (who % 7, who % 2, win, False), (who, who % 2, -win, False)):
            result, _ = p.calibrate(c, area, who, families, outcome, use)
            self.assertEqual(result[0], expected)
            self.assertFalse(result[1:].any())

    def test_quota_and_prefix(self):
        d, state = active()
        state["known"][0] = False
        state["allow_a"][1] = False
        state["allow_b"][2] = False
        y, masks = p.choose(state, d.people)
        self.assertEqual(np.flatnonzero(masks["double"])[:2].tolist(), [3, 4])
        self.assertEqual(int(masks["double"].sum()), 240)
        self.assertAlmostEqual(y["low"][0]-state["q"][0], p.SIZE/4)
        self.assertTrue(np.all(masks["matched"] == masks["double"]))
        results = audit.risk(d, state, y, masks, audit._paid(d, y, masks))
        self.assertEqual(results["breach"]["logit"], 0)
        self.assertLess(results["ceiling"], .008)
        for n in (2, 5, 15):
            prefix, _ = p.choose({k: v[:n] for k, v in state.items()}, d.people[:n])
            for k in p.NAMES:
                np.testing.assert_array_equal(y[k][:n], prefix[k])

    def test_donor_rotation(self):
        sign = np.array([1, 1, -1, -1, 1, 1])
        people = np.array([0, 0, 1, 2, 3, 4])
        schools = np.array([1, 1, 1, 2, 1, 1])
        subject = np.array([1, 1, 1, 1, 0, 1])
        mass = np.array([1, 1, 1, 1, 1, 3])
        rot = p.donor(schools, people, np.ones(6), subject, mass < 5, mass, sign)
        self.assertEqual(rot.tolist(), [-1, -1, 1, 0, 0, 0])

    def test_abstention_and_price(self):
        d, state = active()
        state["known"][:] = False
        y, masks = p.choose(state, d.people)
        paid = audit._paid(d, y, masks)
        np.testing.assert_array_equal(paid["logit"], paid["double"])
        prices = paid["low"]-(y["low"]-d.labels)**2
        np.testing.assert_allclose(prices, p.FEE*masks["low"], atol=1.e-14)
        self.assertFalse(masks["double"].any())
        self.assertTrue(masks["no_support"].any())

    def test_independent(self):
        d, graph = fixture()
        checker = replay.Check()
        state, support = p.collect(d, graph, checker)
        y, masks = p.choose(state, d.people)
        paid = audit._paid(d, y, masks)
        self.assertEqual(support["fits"], 60)
        self.assertEqual(checker.verify(state, d, masks, paid)["heads"], 240)
        with self.assertRaises(ArithmeticError):
            paid["double"][0] += .01
            checker.verify(state, d, masks, paid)

    def test_matched_slots(self):
        d, state = active()
        _, masks = p.choose(state, d.people)
        costs = audit.matched_quota(d, state, masks["double"])
        self.assertEqual(costs["movable"]["uniform"], 240)
        self.assertEqual(costs["comparisons"]["first"]["difference"], 0.)


if __name__ == "__main__":
    unittest.main()
