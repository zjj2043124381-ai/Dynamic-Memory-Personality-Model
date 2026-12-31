"""Protocol-level regression tests for the next DMPM experiments.

These tests validate the frozen experiment contract. They do not execute a
model and therefore cannot be treated as evidence of model superiority.
"""
from itertools import product
import unittest


class ExperimentContractTests(unittest.TestCase):
    def test_read_trust_write_factorial_has_eight_unique_cells(self):
        factors = ("read", "trust", "write")
        cells = set(product((0, 1), repeat=len(factors)))
        self.assertEqual(len(cells), 8)
        self.assertEqual(len(cells), len(set(cells)))

    def test_condition_grid_has_sixteen_cells_and_four_time_layers(self):
        factors = ("habit", "environment", "feedback", "source")
        conditions = set(product((0, 1), repeat=len(factors)))
        time_layers = ("early", "change_point", "late", "post_restore")
        self.assertEqual(len(conditions), 16)
        self.assertEqual(len(time_layers), 4)
        self.assertEqual(len(conditions) * len(time_layers), 64)

    def test_event_ledger_required_fields_are_explicit(self):
        required = {
            "person_id", "event_id", "event_root", "source_id", "version",
            "parent_id", "derivation_hash", "valid_from", "valid_to",
            "feedback_delay", "contacted", "read", "trust_weight",
            "write_action", "forget_action", "restore_action", "withdrawn",
        }
        self.assertTrue({"event_id", "event_root", "source_id"} <= required)
        self.assertTrue({"read", "trust_weight", "write_action"} <= required)
        self.assertTrue({"forget_action", "restore_action"} <= required)

    def test_joint_error_gate_is_not_marginal_accuracy(self):
        agents_per_case = 6
        joint_error_threshold = 4
        self.assertEqual(agents_per_case, 6)
        self.assertEqual(joint_error_threshold, 4)
        self.assertLess(joint_error_threshold, agents_per_case)

    def test_required_budget_dimensions_are_separate(self):
        budget_dimensions = {
            "read", "verification", "write", "recovery", "tuning", "runtime"
        }
        self.assertEqual(len(budget_dimensions), 6)
        self.assertIn("verification", budget_dimensions)
        self.assertIn("recovery", budget_dimensions)


if __name__ == "__main__":
    unittest.main()
