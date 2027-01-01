"""Synthetic checks for R48's common daily lookup. No timing or sealed logs."""
from copy import deepcopy
from importlib.util import find_spec
import unittest
from unittest.mock import patch

if find_spec("psutil") is None:
    raise unittest.SkipTest("R48 tariff modules require psutil")

from dmpm.activation_cost import encode
from research.round48 import cache, cost, unordered_common as common, unordered_cost as native


ARMS = ("unordered", "unordered_fixed", "unordered_static", "switch", "person48",
        "tuned", "step90", "equal", "fixed90", "q", "window", "adaptive")
ALL_METHODS = ARMS+("guard10",)
FIT = [.27, .61, .83]


def packet(count):
    first = [[j, j % 3, 1] for j in range(count)]
    repeated = [[2, 0], [0, 1], [2, 1], [1, 0], [0, 0]]*23
    return [[[], first], [repeated, [[51, 2, 0], [51, 2, 0]]],
            [[], [[52, 2, 0], [52, 2, 0], [53, 2, 0]]],
            [[[2, 1], [0, 0], [2, 0]], []]]


class CommonReuseTests(unittest.TestCase):
    def test_exact_per_target_and_per_account_including_summation_order(self):
        for arm in ALL_METHODS:
            with self.subTest(arm=arm):
                for n in (3, 49, 50):
                    h = packet(n)
                    raw, expanded = [], []
                    before = native.predictor(arm)(h, arm, FIT, trace=raw)
                    after = common.predict(iter(h), arm, FIT, trace=expanded)
                    self.assertEqual(encode([before, raw]), encode([after, expanded]))
                    self.assertEqual(encode(before), encode(common.predict(h, arm, FIT)))
                    self.assertEqual([len(x) for x in expanded], [115, 3])
                    self.assertEqual(expanded[0][0], expanded[0][2])
                    # Longer all-positive prefixes can legitimately clip twice.
                    if n == 3:
                        self.assertNotEqual(expanded[0][0], expanded[1][0])

    def test_targets_cannot_train_today_or_tomorrow(self):
        first = packet(3)
        second = deepcopy(first)
        for targets, _ in second:
            for target in targets:
                target[1] = 1-target[1]
        for arm in ALL_METHODS:
            with self.subTest(arm=arm):
                a, b = [], []
                left = common.predict(first, arm, FIT, trace=a)
                right = common.predict(second, arm, FIT, trace=b)
                self.assertEqual(encode(a), encode(b))
                self.assertNotEqual(left, right)

    def test_one_outer_lookup_for_every_arm_preserves_context_multiplicity(self):
        h = packet(3)
        seen = []
        reuse = cache._reuse

        def capture(history, arm, fit, original, modern, trace):
            def wrapped(grouped, policy, model, *, trace):
                batch = list(grouped)
                seen.append((policy, [list(ts) for ts, _ in batch], [cs for _, cs in batch]))
                return original(batch, policy, model, trace=trace)
            return reuse(history, arm, fit, wrapped, modern, trace)

        with patch.object(cache, "_reuse", capture):
            for arm in ALL_METHODS:
                common.predict(h, arm, FIT)
        self.assertEqual([name for name, _, _ in seen], list(ALL_METHODS))
        for _, queries, contexts in seen:
            self.assertEqual(queries, [[], [(2, 0), (0, 0), (1, 0)], [], [(2, 0), (0, 0)]])
            self.assertEqual(contexts, [cs for _, cs in h])

    def test_complete_worker_roster_and_rejection_before_dispatch(self):
        self.assertEqual(native.ARMS, ARMS)
        self.assertEqual(native.GATE, ARMS[1:])
        with patch.object(cost, "worker") as forward:
            for arm in ARMS:
                common.worker("data", "serve", arm, "out")
                forward.assert_called_with("data", "serve", arm, "out", predict=common.predict)
            for arm in ("archive", "consensus", "", "raw"):
                with self.assertRaises(ValueError):
                    common.predict(packet(3), arm, FIT)
                with self.assertRaises(ValueError):
                    common.worker("data", "full", arm, "out")
            with self.assertRaises(ValueError):
                common.worker("data", "checkpoint", "unordered", "out")
            self.assertEqual(forward.call_count, len(ARMS))
