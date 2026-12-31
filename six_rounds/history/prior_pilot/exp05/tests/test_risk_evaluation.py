import json
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_evaluation import (
    cvar,
    compare_policies,
    evaluate_policy,
    quantile,
    run_experiment,
    select_policy,
    synthetic_policies,
)


class TailStatisticTests(unittest.TestCase):
    def test_quantile_is_linear_and_cvar_uses_worst_people(self):
        self.assertAlmostEqual(quantile([1, 2, 3, 4], 0.5), 2.5)
        self.assertAlmostEqual(cvar([1, 2, 3, 4], 0.5), 3.5)
        self.assertAlmostEqual(cvar([1, 2, 3, 4], 1.0), 2.5)

    def test_bad_alpha_and_empty_values_are_rejected(self):
        with self.assertRaises(ValueError):
            cvar([], 0.2)
        with self.assertRaises(ValueError):
            cvar([1, 2], 0.0)
        with self.assertRaises(ValueError):
            quantile([1], 1.1)


class PerPersonEvaluationTests(unittest.TestCase):
    def test_mean_and_max_risk_keep_worst_person_visible(self):
        losses = [[0.1, 0.2], [0.9, 1.0], [0.3, 0.4]]
        utility = [[1 - x for x in row] for row in losses]
        out = evaluate_policy(losses, utility, risk_limit=0.6, service_floor=0.5)
        self.assertAlmostEqual(out.mean_loss, 0.48333333333333334)
        self.assertAlmostEqual(out.worst_individual_loss, 0.95)
        self.assertEqual(out.risk_violations, 1)
        self.assertEqual(out.floor_violations, 1)
        self.assertFalse(out.feasible)
        self.assertAlmostEqual(out.coverage, 1.0)
        self.assertAlmostEqual(out.floor_coverage, 2 / 3)
        max_out = evaluate_policy(losses, utility, risk_measure="max", risk_limit=0.95)
        self.assertEqual(max_out.risk_violations, 1)

    def test_trajectory_cvar_is_per_person_not_population_only(self):
        losses = [[0.0, 0.0, 1.0, 1.0], [0.2, 0.2, 0.2, 0.2]]
        out = evaluate_policy(losses, risk_measure="cvar", tail_alpha=0.5)
        self.assertAlmostEqual(out.person_risk[0], 1.0)
        self.assertAlmostEqual(out.person_risk[1], 0.2)
        self.assertAlmostEqual(out.cvar_loss, 0.5)

    def test_shape_and_constraint_lengths_are_checked(self):
        with self.assertRaises(ValueError):
            evaluate_policy([[1, 2], [3]], [[0, 0], [0, 0]])
        with self.assertRaises(ValueError):
            evaluate_policy([1, 2], risk_limit=[0.1])
        with self.assertRaises(ValueError):
            evaluate_policy([1, 2], served=[True])


class PolicySelectionTests(unittest.TestCase):
    def test_selection_prefers_average_utility_when_feasible(self):
        policies = {
            "a": {"losses": [[0.1], [0.2]], "utilities": [[0.9], [0.8]]},
            "b": {"losses": [[0.2], [0.3]], "utilities": [[0.8], [0.7]]},
        }
        chosen, all_metrics = select_policy(policies, risk_limit=0.5, service_floor=0.5)
        self.assertEqual(chosen.name, "a")
        self.assertEqual(len(all_metrics), 2)

    def test_round_four_synthetic_selection_trades_mean_for_tail(self):
        chosen, metrics = select_policy(synthetic_policies(), risk_limit=0.60, service_floor=0.50)
        self.assertEqual(chosen.name, "tail_protected")
        mean_optimal = next(m for m in metrics if m.name == "mean_optimal")
        self.assertGreater(mean_optimal.mean_utility, chosen.mean_utility)
        self.assertGreater(mean_optimal.cvar_loss, chosen.cvar_loss)
        self.assertGreater(mean_optimal.worst_individual_loss, chosen.worst_individual_loss)
        self.assertTrue(chosen.feasible)
        self.assertFalse(mean_optimal.feasible)

    def test_no_feasible_policy_is_explicit(self):
        with self.assertRaises(ValueError):
            select_policy({"bad": {"losses": [[1.0], [1.0]], "utilities": [[0.0], [0.0]]}}, risk_limit=0.1, service_floor=0.5)


class ArtifactTests(unittest.TestCase):
    def test_run_writes_replayable_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_experiment(tmp)
            path = Path(tmp)
            self.assertEqual(summary["chosen_policy"], "tail_protected")
            self.assertTrue((path / "summary.json").exists())
            self.assertTrue((path / "policy_metrics.csv").exists())
            self.assertTrue((path / "per_person.csv").exists())
            saved = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["artifact_sha256"], summary["artifact_sha256"])
            self.assertTrue(all(summary["checks"].values()))


if __name__ == "__main__":
    unittest.main()

