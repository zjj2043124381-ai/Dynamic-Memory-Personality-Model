"""Boundaries for the frozen external transfer decision."""
from unittest import TestCase
from unittest.mock import patch
from research.round67 import study


class Study(TestCase):
    def test_conflict_uses_past_and_current_key_only(self):
        a, b = [1, 0, -1, 0], [1, 0, -1, 1]
        h = [[a, 0], [a, 1], [b, 0]]
        self.assertTrue(study.affected(h, [[a]]))
        self.assertTrue(study.affected(h, [[b], [a]]))
        self.assertFalse(study.affected(h, [[b, 1]]))
        self.assertFalse(study.affected([h[0], h[0]], [[a]]))
        self.assertFalse(study.affected([], [[a]]))

    def test_empty_or_harmful_conflict_fails(self):
        def group(d, h):
            return {"n":2, "paired":{"memory":{"gap":d, "harm_rate":h}}}
        self.assertFalse(study.conflict_pass({"n":0}))
        self.assertTrue(study.conflict_pass(group(0., .5)))
        self.assertFalse(study.conflict_pass(group(-.1, .501)))
        self.assertFalse(study.conflict_pass(group(.001, .2)))

    def test_dose_and_coverage_are_separate(self):
        sample = {"rows":[[0, 0, "test", [], []], [0, 0, "test", [0]*5, []]]}
        with patch.object(study.engine, "compile_model", side_effect=lambda m,k:k), \
             patch.object(study.engine, "forecasts", side_effect=[
                 [.5, .5], [.5, .5], [.5, .5, .5], [.504, .501, .5]]):
            z = study.transitions(sample, {})
        self.assertEqual((z["people"], z["positions"], z["touched"], z["altered"]), (2, 5, 1, 2))
        self.assertEqual(z["over_cap"]+z["short_altered"], 0)
