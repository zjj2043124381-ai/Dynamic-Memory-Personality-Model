"""Boundary tests for the upper-grade custody, information and debit conditions."""
from unittest import TestCase

from research.round68 import source, study, reserve


class Panel(TestCase):
    def test_only_registered_nations(self):
        self.assertEqual(set(source.PINS), set(study.SEEDS))
        self.assertEqual(len(set(study.SEEDS.values())), 3)
        self.assertEqual(sum(v[1] for v in source.PINS.values()), 16764)
        self.assertEqual(len(set(v[-1] for v in source.PINS.values())), 3)

    def test_invalid_stage_and_duplicate(self):
        row = [1, "q", "test", [], [[[0, 2, -1, 3], 0]]]
        self.assertEqual(source.frame([row], "test")["counts"]["cold"], 1)
        for bad in ([], [row, row], [row[:4]+[[]]]):
            with self.assertRaises(ValueError):
                source.frame(bad, "test")
        with self.assertRaises(ValueError):
            source.frame([row], "dev")

    def test_no_effect_on_short_or_unfitted_keys(self):
        x = [1, 2, -1, 3]
        y = [1, 99, -1, 3]
        fit = source.frame([[1, "a", "fit", [[x, 1]], [[x, 0]]],
                            [1, "b", "fit", [[x, 0]], [[x, 1]]]], "dev")
        model = reserve.fit(fit)
        rows = [[2, "c", "test", [[x, 1]]*4, [[x, 1], [x, 0]]],
                [2, "d", "test", [[x, 0]]*7, [[y, 1], [y, 0]]]]
        z = study.controls(source.frame(rows, "test"), model)
        self.assertEqual((z["changes"], z["unsupported"], z["max_charge"]), (0, 2, 0))

    def test_unseen_controls_are_rejected(self):
        with self.assertRaises(ValueError):
            source.build(None, None, "ITA")

    def test_duplicated_control_id_is_invalid(self):
        from research.round66.source import _validate
        with self.assertRaises(ValueError):
            _validate([[3, "x", 1, 1, 2.], [4, "x", 1, 0, 1.]], 2, 2, 1)
