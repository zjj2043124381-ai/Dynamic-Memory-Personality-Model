import itertools
import math
import unittest

import sys
from importlib.util import find_spec

if sys.flags.no_site and find_spec("numpy") is None:
    raise unittest.SkipTest("standard-library run without NumPy")

import numpy as np

from dmpm import timing as t


def replay(public, alternative, y, bits):
    # Use probability-space Bayes updates instead of log ratios or plan matrices.
    w, total, paid = .5, 0., False
    for j, use in enumerate(bits):
        if not use:
            paid = False
            continue
        block = slice(j*25, (j+1)*25)
        fee = .0011 + (.00025 if j and not paid else 0.)
        for a, b, obs in zip(public[block], alternative[block], y[block]):
            if obs < 0:
                a, b = 1.-a, 1.-b
            mix = (1-w)*a+w*b
            total += math.log(mix/a)-fee
            w = w*b/mix
        paid = True
    return total/150


def fake(n, seed):
    rng = np.random.default_rng(seed)
    public = rng.uniform(.28, .72, (n, 150))
    alt = public+rng.uniform(-.11, .11, public.shape)
    y = rng.choice((-1, 1), public.shape)
    return public, alt, y


class TimingTest(unittest.TestCase):
    def test_gaps_and_holdout(self):
        history = {j: (1., -1., 1.) for j in range(2, 122)}
        clean = {j: (-1., -1., 1.) for j in range(2, 152)}
        missing = dict(history)
        for j in (3, 15, 16):
            del missing[j]
        broken = dict(clean)
        del broken[70]
        data = [(history, clean), (missing, clean), (history, broken), (missing, broken)]
        pairs = t.eligible(data)
        original, _ = t.own.nspn.contiguous(data)
        self.assertEqual((len(pairs), len(original)), (1, 1))
        pieces, current = pairs[0]
        self.assertEqual(list(map(len, pieces)), [1, 11, 105])
        self.assertEqual(current.shape, (150, 3))
        for key in t.SCALE:
            p = np.zeros(13)
            rows = np.vstack(pieces)
            ref = t.own.profile(rows, p, key)
            np.testing.assert_array_equal(t.offset((rows,), p, key), ref)
            self.assertGreater(np.linalg.norm(t.offset(pieces, p, key)-ref), 1.e-6)
        with self.assertRaises(ValueError):
            t.segments({})

    def test_every_schedule_and_local_label(self):
        p, q, y = fake(4, 71)
        scores = t.blocks(p, q, y)
        paths = t.returns(scores.log_ratio)
        labels = t.contrasts(paths)
        for i in range(len(p)):
            values = {(1,)+tail: replay(p[i], q[i], y[i], (1,)+tail)
                      for tail in itertools.product((0, 1), repeat=5)}
            np.testing.assert_allclose(list(values.values()), paths[i], atol=1.e-14)
            for j in range(1, 32):
                pre = tuple(map(int, bin(j)[2:]))
                tail = (1,)*(5-len(pre))
                delta = values[pre+(1,)+tail]-values[pre+(0,)+tail]
                self.assertAlmostEqual(delta, labels[i, j-1], places=13)

    def test_hidden_logs_and_future_not_inputs(self):
        p, q, y = fake(4, 53)
        base = t.blocks(p, q, y)
        for j in range(1, 32):
            bits = bin(j)[2:]
            stop = len(bits)*25
            pp, qq, yy = p.copy(), q.copy(), y.copy()
            pp[:, stop:] = .031
            qq[:, stop:] = .936
            yy[:, stop:] *= -1
            for k, bit in enumerate(bits):
                if bit == "0":
                    qq[:, k*25:(k+1)*25] = .801
            other = t.blocks(pp, qq, yy)
            np.testing.assert_array_equal(t.features(base, j), t.features(other, j))
        # A genuinely purchased score is allowed to change the input.
        self.assertFalse(np.array_equal(t.features(base, 1),
                                        t.features(t.blocks(p, 1.-q, y), 1)))

    def test_equal_budget_randomization(self):
        path = np.tile(np.arange(32.), (32, 1))
        avg = t.matched(path, np.arange(32))
        indices = [bin(i)[2:] for i in range(32, 64)]
        def key(bits):
            return bits.count("1"), bits.count("01")
        for i, bits in enumerate(indices):
            same = [j for j, b in enumerate(indices) if key(b) == key(bits)]
            self.assertAlmostEqual(avg[i], sum(same)/len(same))
            self.assertTrue(np.allclose(t.COST[i], t.COST[same]))
        self.assertAlmostEqual(avg[-1], 31.)
        self.assertAlmostEqual(avg[0], 0.)

    def test_follow_and_pause_modes(self):
        data = t.blocks(*fake(3, 51))
        info = t.inputs(data)
        info[:, :, 6] = np.array([.19, .2, .25])[:, None]
        heads = np.zeros((3, 31, 2))
        heads[1] = [1, 2]
        heads[2] = [1, 0]
        def check(rule, expected):
            plan, visited = t.follow(t.decisions(info, heads, rule))
            self.assertEqual(visited.shape, (3, 5))
            self.assertEqual(plan.tolist(), expected)
        check("stop", [0, 31, 31])
        check("gap", [10, 31, 31])
        check("net", [0, 0, 31])
        check("guard", [31, 31, 31])

    def test_public_null_fee_and_accounting(self):
        p, _, y = fake(7, 121)
        identical = t.blocks(p, p.copy(), y)
        scores, doc = t.evaluate(identical, identical)
        for row in doc["outcomes"].values():
            self.assertAlmostEqual(row["gross"], 0.)
        np.testing.assert_allclose(scores["all"], -.0011)
        np.testing.assert_allclose(scores["fixed"], -.001)
        np.testing.assert_allclose(scores["net"], scores["random"]-5.e-6)
        d = doc["decisions"]
        self.assertEqual(sum(d[j]["n"] for j in ("pause", "stay", "resume")), 35)
        self.assertEqual(sum(d["counts"]), 7)
        self.assertEqual(d["pause"]["errors"], 0)

    def test_bootstrap_and_tail_rule(self):
        scores = {k: np.zeros(8) for k in
                  ("public", "all", "stop", "gap", "random", "net")}
        models = {k: scores.copy() for k in t.SCALE}
        models["linked"]["net"] = np.full(8, .002)
        result = t.compare(models, 503)
        self.assertEqual(len(result["over"]), 9)
        self.assertTrue(result["success"])
        models["linked"]["net"][0] = -.02
        outcome = t.compare(models, 503)
        self.assertFalse(outcome["tail_ok"])
        self.assertFalse(outcome["success"])
        self.assertEqual(outcome, t.compare(models, 503))

    def test_skip_ledger_all_paths(self):
        plans, visited = [], []
        for i in range(32):
            bits = bin(i+32)[2:]
            plans.append(i)
            visited.append([int(bits[:j], 2)-1 for j in range(1, 6)])
        values = np.random.default_rng(1381).normal(size=(32, 32))
        index = np.array(visited)
        heads = np.ones((32, 31, 2))
        out = t.pause_account(values, np.array(plans), index, heads)
        self.assertEqual(out["total"]["n"], 80)
        delta = (values.diagonal()-values[:, -1]).mean()
        self.assertAlmostEqual(out["start"]["net"]+out["extend"]["net"], delta)
        self.assertAlmostEqual(out["total"]["saved"]-out["total"]["missed"], delta)
        index[0, -1] = 2
        with self.assertRaises(ArithmeticError):
            t.pause_account(values, np.array(plans), index, heads)

    def test_guard_shapes(self):
        p, q, y = fake(2, 9)
        with self.assertRaises(ValueError):
            t.blocks(p, q[:, 1:], y)
        q[0, 0] = np.nan
        with self.assertRaises(ValueError):
            t.blocks(p, q, y)
        with self.assertRaises(ValueError):
            t.returns(np.zeros((2, 5)))
        with self.assertRaises(ValueError):
            t.features(None, 32)
        with self.assertRaises(ValueError):
            t.follow(np.zeros((2, 31)))


if __name__ == "__main__":
    unittest.main()
