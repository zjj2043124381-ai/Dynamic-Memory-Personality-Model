"""Synthetic R49 checks independent of the public dataset."""
from importlib.util import find_spec
import json
from math import fsum
import unittest

if find_spec("numpy") is None:
    raise unittest.SkipTest("R49 joint bootstrap requires NumPy")

import numpy as np

from research.round49.risk import assess


def tail(v):
    x = sorted(v, reverse=True)
    k, m = divmod(len(x), 20)
    return (20*fsum(x[:k]) + m*x[k])/len(x)


class BlockRiskTests(unittest.TestCase):
    def test_unequal_blocks_equal_accounts_and_strict_incidence(self):
        result = assess({"x": [.05, .05, 0], "y": [0, 0, .06]},
                        [20, 20, 9], list("AAB"), [("x", "y")])
        json.dumps(result, allow_nan=False)
        r = result["x-y"]
        self.assertEqual(r["bank_means"], {"A": .05, "B": -.06})
        self.assertAlmostEqual(r["mean"]["estimate"], .04/3)  # equal blocks give -.005
        self.assertAlmostEqual(r["tail"]["estimate"], -.01)
        self.assertAlmostEqual(r["paired"]["estimate"], .05)
        self.assertEqual(r["incidence"]["estimate"], 2/3)
        x = assess({"x": [0, 1e-14, 2e-14], "y": [0]*3},
                   [1, 2, 3], list("AAB"), [("x", "y")], draws=100)
        self.assertAlmostEqual(x["x-y"]["incidence"]["estimate"], 1/3)

    def test_shared_bootstrap_matches_explicit_row_repetition(self):
        ids = [1]*2 + [4]*3 + [8]*6 + [12]*11
        banks = list("A"*5 + "B"*17)
        scores = {"a": np.arange(22)/23, "b": np.arange(22)[::-1]/23,
                  "c": (np.arange(22)%4)/4}
        pairs = [("a", "b"), ("c", "a")]
        groups = [np.flatnonzero(np.array(ids) == k) for k in sorted(set(ids))]
        def stats(ind):
            effects = []
            for a, b in pairs:
                x, y = scores[a][ind], scores[b][ind]
                effects.append([(x-y).mean(), tail(x)-tail(y), tail(x-y), ((x-y) > 1e-14).mean()])
            return np.array(effects)
        point = stats(np.arange(22))
        picks = np.random.Generator(np.random.PCG64(49)).integers(4, size=(193, 4))
        boot = np.array([stats(np.concatenate([groups[i] for i in sample])) for sample in picks])
        sd = boot.std(axis=0, ddof=1)
        q = np.quantile(((point-boot)/sd).max(axis=(1, 2)), .95, method="higher")
        result = assess(scores, ids, banks, pairs, draws=193, seed=49)
        for i, (a, b) in enumerate(pairs):
            row = result[a+"-"+b]
            for j, k in enumerate(("mean", "tail", "paired", "incidence")):
                self.assertAlmostEqual(row[k]["estimate"], point[i, j], 13)
                self.assertAlmostEqual(row[k]["upper"], min(1., point[i, j]+q*sd[i, j]), 13)

    def test_zero_variation_fails_closed(self):
        r = assess({"a": [0]*4, "b": [1]*4}, [0, 0, 9, 9], list("AABB"),
                   [("a", "b")], draws=100)["a-b"]
        self.assertEqual(r["paired"], dict(estimate=-1., upper=1.))
        self.assertEqual(r["incidence"], dict(estimate=0., upper=1.))

    def test_reject_malformed_inputs(self):
        args = dict(scores={"x": [0., 1.], "y": [.1, .2]}, blocks=[0, 1],
                    banks=["A", "B"], contrasts=[("x", "y")])
        for key, values in (("blocks", ([0, 0], [0., 1.], [0], [[0], [1]])),
                            ("banks", (["A", "A"], ["A", "C"])),
                            ("contrasts", ([], [("x", "z")], [("x", "y")]*2, [("x", "x")])),
                            ("seed", (-1, True)), ("draws", (1, 2.5)),
                            ("scores", (dict(x=x, y=[0, 0]) for x in
                                        ([.2], [0, 1.1], [0, np.nan], [[0], [1]])))):
            for value in values:
                with self.subTest(field=key, arg=value), self.assertRaises(ValueError):
                    assess(**{**args, key: value})


    def test_block_ids_cannot_join_unrelated_banks(self):
        with self.assertRaises(ValueError):
            assess({"a": [.1]*4, "b": [.2]*4}, [0, 1, 0, 1], list("AABB"), [("a", "b")])

    def test_ambiguous_keys_rejected(self):
        scores = {k: [0., .5] for k in ("x-y", "z", "x", "y-z")}
        with self.assertRaises(ValueError):
            assess(scores, [0, 1], list("AB"), [("x-y", "z"), ("x", "y-z")])
