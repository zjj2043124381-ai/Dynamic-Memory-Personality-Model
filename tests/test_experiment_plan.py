"""Tests for the frozen experiment plan contract."""
import unittest

from dmpm.experiment_contract import (
    LAYERS,
    condition_grid,
    make_plan,
    validate_plan,
)


class ExperimentPlanTests(unittest.TestCase):
    def test_plan_has_16_conditions_and_four_layers(self):
        plan = make_plan()
        self.assertEqual(len(condition_grid()), 16)
        self.assertEqual(len(plan), 64)
        self.assertEqual({row.layer for row in plan}, set(LAYERS))
        self.assertEqual(len({(row.condition.key(), row.layer) for row in plan}), 64)

    def test_plan_has_equal_budget_and_unique_seeds(self):
        plan = make_plan(seed_start=123, budget=7)
        validate_plan(plan)
        self.assertEqual({row.budget for row in plan}, {7})
        self.assertEqual(len({row.seed for row in plan}), 64)

    def test_future_leakage_is_rejected(self):
        plan = list(make_plan())
        plan[0] = type(plan[0])(
            condition=plan[0].condition,
            layer=plan[0].layer,
            seed=plan[0].seed,
            budget=plan[0].budget,
            decision_time=2,
            label_end=2,
        )
        with self.assertRaises(ValueError):
            validate_plan(plan)


if __name__ == "__main__":
    unittest.main()
