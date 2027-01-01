import itertools
import unittest

import sys
from importlib.util import find_spec

if sys.flags.no_site and find_spec("numpy") is None:
    raise unittest.SkipTest("standard-library run without NumPy")

import numpy as np

from dmpm import reentry as r

t = r.t


class ReentryTest(unittest.TestCase):
    def test_threshold_checks(self):
        for total in (-1000., -5., 0., 2., 500.):
            crit = r.hurdle(total)
            self.assertTrue(np.isfinite(crit))
            gain = np.logaddexp(0., total+crit)-np.logaddexp(0., total)
            self.assertAlmostEqual(gain, r.PRICE, places=12)
        self.assertEqual(r.hurdle(0., 0.), 0.)
        self.assertGreater(r.hurdle(-.5), r.hurdle(.5))
        with self.assertRaises(ValueError):
            r.hurdle(0., -1.)

    def test_prefixes_and_counterfactual_paths(self):
        rng = np.random.default_rng(55271)
        p = rng.uniform(.3, .7, (32, 150))
        q = p+rng.uniform(-.15, .15, p.shape)
        y = rng.choice((-1., 1.), size=p.shape)
        data = t.blocks(p, q, y)
        take = np.empty((32, 31), bool)
        for j in range(1, 32):
            take[:, j-1] = t.MENU[:, j.bit_length()]
        idx = r.stop_index(take)
        rows = r.records(data, take, p, q, y)
        self.assertEqual(len(rows), 30)
        scores = t.returns(data.log_ratio)

        def val(i, bits):
            return scores[i, int(bits, 2)-32]

        for i, row in enumerate(rows):
            s = bin(32+i)[2:]
            j = s.index("0")
            self.assertEqual(row.first, j)
            self.assertEqual(idx[i], j)
            self.assertEqual(row.resumed, "1" in s[j:])
            pre = "1"*j+"0"
            off = val(i, pre.ljust(6, "0"))
            self.assertAlmostEqual(row.original, scores[i, i]-off)
            self.assertAlmostEqual(row.continuous, val(i, pre.ljust(6, "1"))-off)
            for k, value in enumerate(row.options()):
                self.assertAlmostEqual(value, val(i, (pre+"0"*k+"1").ljust(6, "0"))-off)
            self.assertTrue(all(0 <= v < len(row.later) for v in row.times.values()))
        self.assertEqual(idx[-2:].tolist(), [5, 6])

    def test_hidden_evidence_does_not_select_probe(self):
        rng = np.random.default_rng(761)
        p = rng.uniform(.25, .75, (10, 150))
        q = np.full_like(p, .71)
        y = rng.choice((-1., 1.), size=p.shape)
        take = np.zeros((len(p), 31), bool)
        a = r.records(t.blocks(p, q, y), take, p, q, y)
        q[:, 25:] = .03
        b = r.records(t.blocks(p, q, y), take, p, q, y)
        self.assertEqual([v.times for v in a], [v.times for v in b])
        self.assertFalse(np.allclose(a[0].options(), b[0].options()))
        self.assertFalse(r.report(a)["resumed"])

    def test_preceding_block_only(self):
        score = np.array([1., 0., -.3, .1, 9., 9.])
        out = r.probes(1, score, -score)
        self.assertEqual(out, dict(early=2, final=5, surprise=4, direction=3, opposite=4))
        score[4:] = -1.e8
        self.assertEqual(out, r.probes(1, score, -score))
        self.assertEqual(r.probes(4, score, score)["surprise"], 5)
        with self.assertRaises(ValueError):
            r.probes(5, score, score)

    def test_exact_permutation_law(self):
        rng = np.random.default_rng(5621)
        rows = [r.Row(k, False, float(rng.normal()), rng.normal(size=5-k),
                      {"surprise": j}, 0., 0.) for k, j in
                [(1, 0), (1, 1), (1, 0), (1, 3), (2, 1), (2, 2), (4, 0)]]
        totals = []
        for first, second in itertools.product(itertools.permutations(range(4)),
                                               itertools.permutations((4, 5))):
            perm = first+second+(6,)
            totals.append(np.mean([v.options()[rows[j].times["surprise"]]
                                   for j, v in zip(perm, rows)]))
        answer = r.shuffle(rows, "surprise")
        self.assertAlmostEqual(answer["mean"], totals[0]-np.mean(totals))
        self.assertAlmostEqual(answer["shuffle_sd"], np.std(totals))
        self.assertIsNone(r.report([]))


if __name__ == "__main__":
    unittest.main()
