"""Aggregate parity checker sensitivity tests. Synthetic data only."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from research.round64 import efficiency as e


def case(frozen=False):
    data = dict(items=[[0, 0, 0, 0], [1, 0, 1, 1]], rows=[
        [0, "a", "fit", [], [[0, 0], [1, 1]]],
        [2, "b", "first", [[1, 0]], [[1, 1]]],
        [3, "c", "recover", [[0, 1]], [[1, 0], [0, 0], [0, 1]]],
    ])
    fitted = dict(frozen=frozen, mean=[.4, .8])
    for name, size in (("base", 9), ("logit", 14), ("window", 2), ("ema", 2)):
        fitted[name] = [[-.13, .27], [.75/(i+2) for i in range(size)]]
    return data, fitted


class EfficiencyTests(TestCase):
    def test_both_clocks_all_paths_no_mutation(self):
        for frozen in (False, True):
            data, model = case(frozen)
            before = deepcopy((data, model))
            result = e.check(data, model)
            self.assertEqual(before, (data, model))
            self.assertTrue(result["identical"])
            self.assertEqual(result["people"], 3)
            self.assertEqual((result["status"], result["release"]), ("PARTIAL", "BLOCKED"))
            arms = {"base", "logit", "window", "ema", "equal"}
            if not frozen:
                arms.add("dynamic_q")
            self.assertEqual(set(result["arms"]), arms)
            for score in result["arms"].values():
                self.assertEqual(score, dict(forecasts=6, mismatches=0, max_abs_diff=0.,
                                             loss_mismatches=0))

    def test_changed_single_arm_is_detected(self):
        original = e.fast.forecasts
        def changed(row, comp):
            for p in original(row, comp):
                yield p + .01 if comp.arm == "logit" else p

        with patch.object(e.fast, "forecasts", changed):
            result = e.check(*case())
        self.assertFalse(result["identical"])
        altered = result["arms"]["logit"]
        self.assertEqual((altered["mismatches"], altered["loss_mismatches"]), (6, 3))
        self.assertAlmostEqual(altered["max_abs_diff"], .01)
        self.assertEqual(result["arms"]["dynamic_q"]["mismatches"], 0)

    def test_shortened_stream_cannot_pass(self):
        with patch.object(e.fast, "forecasts", lambda *_: iter(())):
            with self.assertRaises(ValueError):
                e.check(*case())

    def test_non_development_empty_or_unobserved_rows_rejected(self):
        for split, targets in [("test", [[0, 1]]), ("fit", []), ("recover", [[0, None]])]:
            data, model = case(True)
            data["rows"][1][2] = split
            data["rows"][1][4] = targets
            with self.assertRaises(ValueError):
                e.check(data, model)
        data, model = case()
        data["rows"] = []
        with self.assertRaises(ValueError):
            e.check(data, model)
