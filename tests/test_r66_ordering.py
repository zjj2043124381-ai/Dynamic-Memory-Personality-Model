"""Finite exhaustive certificates. No private packets or timing observations."""
from itertools import permutations
from math import fsum
from random import Random
from types import SimpleNamespace
from unittest import TestCase

from dmpm.activation_cost import encode
from research.round66 import ordering as o


def milli(*rows):
    return [tuple(v/1000 for v in row) for row in rows]


def brute(rows):
    def hit(order):
        return tuple(any(fsum(col[:k]) > .008+1e-12 for k in range(1, len(col)+1))
                     for col in zip(*order))
    hits = [hit(p) for p in permutations(rows)]
    flags = dict(standard=hit(rows), reverse=hit(rows[::-1]),
                 worst=tuple(map(any, zip(*hits))),
                 endpoint=tuple(fsum(col) > .008+1e-12 for col in zip(*rows)))
    return flags, any(not any(values) for values in hits)


class OrderTests(TestCase):
    def test_joint_incompatibility_despite_individually_safe_order(self):
        rows = milli((11, -11), (-11, 11))
        flags, (safe, why, _) = o._classify(rows)
        self.assertEqual(flags["endpoint"], (False, False))
        self.assertEqual(flags["worst"], (True, True))
        self.assertEqual(flags["standard"], (True, False))
        self.assertEqual(flags["reverse"], (False, True))
        self.assertFalse(safe)
        self.assertEqual(why, "no_first")

    def test_first_last_checks_do_not_replace_reachability(self):
        wrong = milli((-10,12), (-1,2), (3,-2), (11,-12))
        right = milli((-7,3), (-4,9), (8,-1), (7,-4))
        for rows, result in ((wrong, False), (right, True)):
            flags, (decision, _, used) = o._classify(rows)
            self.assertEqual((flags, decision), brute(rows))
            self.assertEqual(result, decision)
            if not result:
                self.assertGreater(used, 0)
            self.assertLessEqual(used, 4*8)

    def test_small_exhaustive_permutation_oracle(self):
        rng = Random(666033)
        for n in range(1, 7):
            for _ in range(15):
                rows = [tuple(rng.randint(-12, 13)/1000 for _ in range(3)) for _ in range(n)]
                flags, (yes, _, _) = o._classify(rows)
                self.assertEqual((flags, yes), brute(rows))
                self.assertIsNotNone(yes)

    def test_caps_produce_unknown_not_failure(self):
        rows = milli((-10,12), (-1,2), (3,-2), (11,-12))
        self.assertEqual(o._classify(rows, 0)[1], (None, "total_limit", 0))
        long = rows[:2]+milli((1,-1), (-1,1))*5+rows[2:]
        self.assertEqual(o._classify(long)[1], (None, "row_limit", 0))
        # A trivial order stays decidable despite both caps.
        self.assertEqual(o._classify(milli((-1,1), (1,-1))*8, 0)[1][0], True)

    def test_exact_threshold_once_and_after_cancellation(self):
        for excess, bad in ((0., False), (.5e-12, False), (2e-12, True)):
            flags, _ = o._classify([(-.1,), (.1,), (.008+excess,)])
            self.assertEqual(flags["endpoint"][0], bad)
            self.assertEqual(flags["standard"][0], bad)
            self.assertTrue(flags["worst"][0])
        for values in ([], [()], [(0.,), (0., 1.)], [(float("nan"),)]):
            with self.assertRaises(ValueError):
                o._classify(values)


K = [0, 1, -1, 0]


def packet():
    return dict(schema="r66-frozen-v1", stage="test", rows=[
        [1, "private-1", "test", [], [[K,0],[K,1],[K,1]]],
        [1, "private-2", "test", [], [[K,1],[K,1],[K,0]]],
        [2, "private-3", "test", [], [[K,0]]],
        [3, "private-4", "test", [], [[K,1]]]])


def model():
    arms = {}
    for name, dim in zip(("memory", "pooled", "subject", "logit"), (5,1,2,5)):
        offset = 0. if name == "logit" else .51 if name == "memory" else .5
        arms[name] = dict(arm=name, keys=[K], offset=[offset], beta=[0.]*dim,
                          prior=[.5], frozen=True)
    return arms


class AggregationTests(TestCase):
    def test_private_summary(self):
        summary = o.report(packet(), model())
        hits = summary["breaches"]
        self.assertEqual((summary["people"], summary["forecasts"]), (4,8))
        self.assertEqual([hits[k]["any"] for k in
                          ("standard","reverse","endpoint","worst")], [2,2,1,3])
        self.assertEqual(summary["reverse_changed"], 2)
        self.assertEqual(summary["standard_but_not_endpoint"], 1)
        self.assertEqual(summary["safe_every_order"], 1)
        self.assertEqual(summary["unsafe_every_order"], dict(lower=1, upper=1))
        self.assertEqual(summary["safe_some_order"], dict(lower=3, upper=3))
        self.assertEqual(summary["order_sensitive"], dict(lower=2, upper=2))
        self.assertEqual(summary["unknown"], 0)
        self.assertNotIn(b"private-", encode(summary))
        self.assertEqual(summary["release"], "BLOCKED")

    def test_alternate_engine_frozen_only(self):
        def forecasts(row, name):
            for index, event in enumerate(row[4]):
                self.assertEqual(len(event), 1)
                self.assertEqual(row[:3], (None, None, None))
                yield (.51 if name == "candidate" else .5)+index/100
        engine = SimpleNamespace(ARMS=("candidate","memory"), forecasts=forecasts,
                                 compile_model=lambda _, a: a)
        with self.assertRaisesRegex(ValueError, "sequence-sensitive"):
            o.report(packet(), {}, engine, ("memory",))
        with self.assertRaisesRegex(ValueError, "anchors"):
            o.report(packet(), {}, engine, ("candidate",))

    def test_reject_malformed_input(self):
        for anchors in ((), ("logit","logit"), ("unknown",), ("any",), ("memory",)):
            with self.assertRaises(ValueError):
                o.report(packet(), model(), anchors=anchors)
        for bad in (dict(packet(), stage="dev"), dict(packet(), counts={"forecasts": 1})):
            with self.assertRaises(ValueError):
                o.report(bad, model())
