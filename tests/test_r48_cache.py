"""Synthetic R48 cache equivalence checks. Never start a timed worker."""
from copy import deepcopy
from importlib.util import find_spec
from random import Random
from unittest import TestCase
from unittest.mock import patch

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.safe_strength import predict as original
from research.round48 import cache


FIT = [.5, .6, .09, .99]
H = [
    [[], [[0, 0, 1], [0, 0, 0], [1, 1, 0], [2, 2, 1]]],
    [[[2, 0], [0, 1], [2, 1], [3, 1], [0, 0]], [[1, 1, 1], [1, 1, 0]]],
    [[], [[3, 2, 0], [4, 2, 0]]],
    [[[2, 1], [2, 0], [0, 1]], []],
]


class CacheTests(TestCase):
    def test_exact_arm_set_and_refuse_unchecked_policies(self):
        self.assertEqual(cache.ARMS, ("switch", "person48", "tuned", "step90",
                                     "equal", "fixed90", "q", "window", "adaptive"))
        self.assertEqual(cache.GATE, cache.ARMS[1:])
        with self.assertRaises(ValueError):
            cache.predict(H, "reserve", FIT)
        with self.assertRaises(ValueError):
            cache.predict([[[], H[0][1]]], "switch", FIT)
        with self.assertRaises(ValueError):
            cache.predict([[[[0, 0]], H[0][1]]], "switch", FIT)

    def test_one_query_per_day_topic_no_labels_and_no_context_deduplication(self):
        observed = []

        def capture(history, arm, model, *, trace):
            rows = list(history)
            observed.append(rows)
            return original(rows, arm, model, trace=trace)

        before = deepcopy(H)
        for arm in cache.ARMS:
            with self.subTest(arm=arm), patch.object(cache, "original", capture):
                expanded, raw = [], []
                result = cache.predict(iter(H), arm, FIT, trace=expanded)
                self.assertEqual(result, original(H, arm, FIT, trace=raw))
                self.assertEqual(expanded, raw)
                self.assertEqual([list(t) for t, _ in observed[-1]], [
                    [], [(2, 0), (0, 0), (3, 0)], [], [(2, 0), (0, 0)]])
                self.assertEqual([c for _, c in observed[-1]], [c for _, c in H])
        self.assertEqual(len(observed), len(cache.ARMS))
        self.assertEqual(H, before)

    def test_long_mixed_days_and_rolling_values_preserve_float_order(self):
        rng = Random(48072)
        for n in (3, 49, 50, 51):
            start = [[i, i % 4, int(i < 3 or rng.randrange(2))] for i in range(n)]
            h = [[[], start]]
            for length in (117, 1, 0, 45, 109):
                items = [[rng.randrange(4), rng.randrange(2)] for _ in range(length)]
                context = [[i, i % 4, rng.randrange(2)] for i in rng.choices(range(8), k=16)]
                h.append([items, context])
            for arm in cache.ARMS:
                raw, expanded = [], []
                want = original(h, arm, FIT, trace=raw)
                got = cache.predict(h, arm, FIT, trace=expanded)
                self.assertEqual(encode([want, raw]), encode([got, expanded]))
                self.assertEqual(encode(want), encode(cache.predict(h, arm, FIT)))

    def test_replay_rejects_changed_order_and_mismatched_trace(self):
        other = deepcopy(H)
        other[1][0][0][1] = 1
        hs = [H, other]
        expected = {a: digest(encode([original(h, a, FIT) for h in hs])) for a in cache.ARMS}
        report = cache._replay(iter(hs), FIT, expected)
        self.assertEqual(report["scores"], expected)
        self.assertEqual((report["accounts"], report["days"], report["targets"],
                          report["unique_topics"], report["avoided_queries"]), (2, 4, 16, 10, 6))
        with self.assertRaisesRegex(ValueError, "recorded vectors"):
            cache._replay(reversed(hs), FIT, expected)

        def bad(h, arm, model, *, trace):
            value = original(h, arm, model, trace=trace)
            trace[0].reverse()
            return value

        with patch.object(cache, "predict", bad), self.assertRaisesRegex(ValueError, "trace"):
            cache._replay(hs, FIT, expected)

    def test_forwarding_only_for_permitted_phases(self):
        for phase, arm in (("checkpoint", "switch"), ("full", "reserve")):
            with self.assertRaises(ValueError):
                cache.worker("input", phase, arm, "output")
        if find_spec("psutil"):
            with patch("research.round48.cost.worker") as forward:
                cache.worker("input", "serve", "equal", "output")
                forward.assert_called_once_with("input", "serve", "equal", "output",
                                                predict=cache.predict)
