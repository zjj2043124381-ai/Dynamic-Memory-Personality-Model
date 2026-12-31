import json
import unittest
from unittest.mock import patch

from six_rounds import exp01 as e


class PredictionTests(unittest.TestCase):
    def test_current_outcome_cannot_change_prediction(self):
        prefix = e.trajectory("feedback", "test", 1, 0)[:18]
        for arm, candidates in e.GRID.items():
            for param in candidates:
                a = list(e.forecasts(prefix + ((1, 0, 0),), arm, param))
                b = list(e.forecasts(prefix + ((1, 1, 1), (0, 0, 1)), arm, param))
                self.assertEqual(a, b[:len(a)], arm)

    def test_q_uses_only_lagged_chosen_rewards_by_cue(self):
        rows = [(0, 0, 1), (1, 1, 1), (0, 1, 1), (0, 0, 0), (0, 1, 0)]
        q = [p for p, _ in e.forecasts(rows, "reward_q", (.5, 2.))]
        self.assertAlmostEqual(q[0], .35)
        self.assertAlmostEqual(q[1], .65)
        self.assertAlmostEqual(q[2], e.sigmoid(e.log(.35 / .65) - .5))
        self.assertAlmostEqual(q[3], .35)
        self.assertAlmostEqual(q[4], e.sigmoid(e.log(.35 / .65) + .75))

    def test_context_window_uses_previous_matching_actions(self):
        rows = [(0, 0, 0), (1, 1, 1), (0, 0, 1)]
        self.assertAlmostEqual(list(e.forecasts(rows, "action_window", 1))[-1][0], 1.7 / 3)
        self.assertAlmostEqual(list(e.forecasts(rows, "context_window", 1))[-1][0], .7 / 3)

    def test_dynamic_retries_after_a_bad_read(self):
        rows = [(0, 1, 0)] + [(0, 0, 1)] * 8
        uses = [use for _, use in e.forecasts(rows, "dynamic", .5)]
        self.assertEqual(uses, [False, True] + [False] * 6 + [True])

    def test_actual_folds_and_paired_test(self):
        # Track real generator calls, including their order relative to fitting.
        with patch.object(e, "people", wraps=e.people) as sample:
            result = e.run()
        json.dumps(result, allow_nan=False)
        self.assertEqual({len(set(grid)) for grid in e.GRID.values()}, {6})
        self.assertEqual(result["test_people"], 384)
        expected_calls = []
        for held in e.MECHANISMS:
            others = [m for m in e.MECHANISMS if m != held]
            expected_calls.extend((m, "train") for m in others)
            expected_calls.append((held, "test"))
            fold = result["folds"][held]
            self.assertEqual(fold["train"], others)
            for arm, grid in e.GRID.items():
                self.assertIn(fold["selected"][arm], grid)
        self.assertEqual([call.args for call in sample.call_args_list], expected_calls)
        pooled = result["pooled"]
        for arm in e.GRID:
            if arm != "dynamic":
                self.assertAlmostEqual(pooled[arm]["dynamic_minus_arm"],
                                       pooled["dynamic"]["brier"] - pooled[arm]["brier"])

    def test_person_pairing_preserves_constant_difference(self):
        group = [{arm: (loss + (.125 if arm == "dynamic" else 0), 0)
                  for arm in e.GRID} for loss in (0., .25, .5)]
        q = e.summarize([group])["reward_q"]
        self.assertEqual(q["ci95"], [.125, .125])
        self.assertEqual(q["dynamic_worse_people"], 3)


if __name__ == "__main__":
    unittest.main()
