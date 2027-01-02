"""Self-contained R87 checks. No human records."""
import unittest
from copy import deepcopy

import numpy as np

from research.round78 import gate
from research.round87 import model as m, validation as v


def packets():
    keys = [[s, d, -1, 1] for s in range(2) for d in range(3)]
    train, test = [], []
    for i in range(90):
        h = [[key, int((i*7+j+j*i) % 13 < 6)] for j, key in enumerate(keys)]
        t = [[key, int((i*3+j+j*i) % 17 > 7)] for j, key in enumerate(keys)]
        train.append([i, str(i), "fit", h, t])
        test.append([i//2, str(i), "test", h[::-1], t+[[[1, 77, -1, 4], i%2]]])
    heads = gate.fit(dict(schema=gate.old.m.SCHEMA, stage="dev", rows=train))
    packet = dict(schema=gate.old.m.SCHEMA, stage="test", rows=test)
    return heads, {"XX": packet}


class R87Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.heads, cls.panels = packets()
        cls.bank = m.prepare(cls.panels, cls.heads)
        cls.model = m.fit(cls.bank)

    def test_witness(self):
        # Two upward corrections have the same accuracy, opposite value.
        left = m.binary_witness(.25, .1, .6)
        right = m.binary_witness(.75, .1, .6)
        self.assertEqual(left["error"], right["error"])
        self.assertGreater(left["expected"], 0)
        self.assertLess(right["expected"], 0)
        for q, d in ((.25, .1), (.75, -.1)):
            p = m.binary_witness(q, d, .7)["threshold"]
            self.assertAlmostEqual(m.binary_witness(q, d, p)["expected"], 0.)
        for q, d in ((float("nan"), .25), (.15, -.2), (.7, .5), (.8, 0)):
            with self.assertRaises(ValueError):
                m.binary_witness(q, d, .7)

    def test_future_not_required(self):
        bank = self.bank
        p, d = m.serve(bank.queries, bank.ends, self.model)
        for n in (1, 2, 6):
            small, _ = m.serve(bank.queries[:n], [n], self.model)
            for a in m.ARMS:
                np.testing.assert_allclose(p[a][:n], small[a], atol=1.e-12)
        self.assertEqual(len(p), 15)
        self.assertTrue(np.all(d["error"] <= 1))

    def test_no_feedback(self):
        panels = deepcopy(self.panels)
        for row in panels["XX"]["rows"]:
            row[1] += "x"
            row[0] += 10**6
            for event in row[4]:
                event[1] = 1-event[1]
        altered = m.prepare(panels, self.heads)
        p, _ = m.serve(altered.queries, altered.ends, self.model)
        q, _ = m.serve(self.bank.queries, self.bank.ends, self.model)
        for k in m.ARMS:
            np.testing.assert_allclose(p[k], q[k], atol=1.e-12)

    def test_nested_exclusion(self):
        b = self.bank
        perturbed = b._replace(labels=np.where(b.folds == 0, 1-b.labels, b.labels))
        self.assertEqual(m.fit(perturbed, [1, 2, 3, 4]), m.fit(b, [1, 2, 3, 4]))
        self.assertNotEqual(m.fit(perturbed), m.fit(b))
        self.assertEqual(len({r.school for r in b.queries}), self.model["training"]["schools"])
        self.assertAlmostEqual(self.model["training"]["mass"], len(b.ends))

    def test_worst_case(self):
        y = np.array([0., 1.]*11)
        origin = np.array([.99, .01]*11)
        delta = np.array([.1, -.1]*11)
        step, costs = m.allocate(origin, delta, np.ones(len(y)), [10, 22])
        self.assertLessEqual(costs[:10].sum(), m.BUDGET)
        self.assertLessEqual(costs[10:].sum(), m.BUDGET)
        self.assertGreater(costs[10], 0)
        for target in (y, 1-y):
            gap = (origin+step-target)**2-(origin-target)**2+m.FEE*(step != 0)
            self.assertTrue(np.all(gap <= costs+1.e-12))
        zero, empty = m.allocate(origin, delta, np.ones(len(y))*m.FEE, [22])
        self.assertFalse(np.any(zero) or np.any(empty))

    def test_replay(self):
        result = v.audit(self.bank, self.panels, self.heads)
        self.assertLess(result["replay"]["max_error"], 1.e-11)
        self.assertEqual(result["replay"]["comparisons"], 90*7*len(m.ARMS))
        self.assertEqual(result["safety"]["protected"]["prefix_breaches"]["own"], 0)
        self.assertEqual(result["safety"]["hybrid"]["prefix_breaches"]["direct"], 0)
        self.assertEqual(result["timing"]["actions"], result["cost"]["net"]["actions"])
        self.assertFalse(result["strict_cost"])
        self.assertEqual(result["release"], "BLOCKED")

    def test_mismatched_scores(self):
        p, _, fitted, _, assignment, _ = v.predict(self.bank, self.model)
        p["joint"][0] += .05
        with self.assertRaises(ArithmeticError):
            v.replay.check(self.panels, self.heads, fitted, p, assignment)

    def test_ood_and_cold(self):
        panels = deepcopy(self.panels)
        row = panels["XX"]["rows"][0]
        row[3] = []
        row[4] = [[[0, 999, -1, 0], 1]]
        bank = m.prepare(panels, self.heads)
        p, extra = m.serve(bank.queries, bank.ends, self.model)
        self.assertFalse(bank.queries[0].known)
        self.assertEqual(extra["direction"][0], 0.)
        for a in ("joint", "protected", "net", "always"):
            self.assertEqual(p[a][0], p["own"][0])

    def test_missing_or_duplicate(self):
        panels = deepcopy(self.panels)
        panels["XX"]["rows"][0][1] = panels["XX"]["rows"][1][1]
        with self.assertRaises(ValueError):
            m.prepare(panels, self.heads)
        with self.assertRaises(ValueError):
            m.fit(self.bank, [0])
        with self.assertRaises(ValueError):
            m.serve(self.bank.queries, [1], self.model)
        with self.assertRaises(ValueError):
            m.prepare({}, self.heads)

    def test_tail_mass(self):
        self.assertEqual(v._tail(np.array([2., 3., 7.])), 7.)
        self.assertAlmostEqual(v._tail(np.arange(30)), (20*29+10*28)/30)
        all_results = v.audit(self.bank, self.panels, self.heads, self.model)
        self.assertGreaterEqual(all_results["stress"]["null"]["joint"]["excess"], 0.)

    def test_matched_control(self):
        r = self.bank.queries[0]
        fixtures = [r, r, r._replace(known=not r.known), r]
        bank = m.Bank(fixtures, np.array([1., 0., 0., 0.]), np.ones(4)/4, np.zeros(4), [4])
        predictions = dict(own=np.full(4, .5), net=np.array([.502, .5, .5, .5]))
        extra = dict(direction=np.array([.1, .1, .1, -.1]), error=np.array([.9, .1, .1, .1]))
        result = v.matched(bank, predictions, extra, np.ones(4))
        self.assertEqual(result["movable_actions"], 1)
        self.assertAlmostEqual(result["net_vs"]["error"]["excess"], -.001)
        self.assertAlmostEqual(result["net_vs"]["uniform"]["excess"], -.0005)
        self.assertEqual(result["price"], m.FEE)


if __name__ == "__main__":
    unittest.main()
