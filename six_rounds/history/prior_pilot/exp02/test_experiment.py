import json
import tempfile
import unittest
from pathlib import Path

from experiment import (
    BUDGET_PER_CASE,
    Case,
    canonical_hash,
    decision_label,
    fit_dynamic_q,
    fit_isotonic_calibrator,
    generate_cases,
    run_experiment,
    run_strategy,
)


class Experiment02Tests(unittest.TestCase):
    def test_generation_is_reproducible_and_has_both_splits(self):
        a = generate_cases(120, seed=17)
        b = generate_cases(120, seed=17)
        self.assertEqual(a, b)
        self.assertIn("train", {c.split for c in a})
        self.assertIn("test", {c.split for c in a})
        self.assertTrue(any(c.oracle_action == "read" for c in a))
        self.assertTrue(any(c.oracle_action == "skip" for c in a))

    def test_decision_labels_are_exhaustive(self):
        self.assertEqual(decision_label("read", "skip"), "false_forgetting")
        self.assertEqual(decision_label("skip", "read"), "false_restore")
        self.assertEqual(decision_label("read", "read"), "correct_read")
        self.assertEqual(decision_label("skip", "skip"), "correct_skip")

    def test_dynamic_q_uses_observable_cue_and_budget(self):
        cases = generate_cases(200, seed=21)
        model = fit_dynamic_q(cases)
        knots = fit_isotonic_calibrator(cases, model)
        ledger, summary = run_strategy(cases, "dynamic_q", model, knots)
        self.assertEqual(len(ledger), 200)
        self.assertLessEqual(max(r["reads_used"] for r in ledger), BUDGET_PER_CASE)
        self.assertGreaterEqual(summary["brier"], 0.0)
        self.assertLessEqual(summary["brier"], 1.0)
        for row in ledger:
            self.assertEqual(set(row["observable"]), {"cue"})
            self.assertNotIn("need", row["observable"])
            self.assertNotIn("gain", row["observable"])
            self.assertNotIn("harm", row["observable"])

    def test_counterfactual_utility_and_cost_labels(self):
        cases = [
            Case(0, "test", True, 1.5, 0.1, 0.0),
            Case(1, "test", False, 0.2, 1.2, 0.0),
        ]
        model = fit_dynamic_q(cases[:1] + [Case(2, "train", True, 1.4, 0.1, 2.0), Case(3, "train", False, 0.2, 1.2, -2.0)])
        ledger, _ = run_strategy(cases, "never_read", model)
        self.assertEqual(ledger[0]["decision_label"], "false_forgetting")
        self.assertGreater(ledger[0]["false_forgetting_cost"], 0.0)
        self.assertEqual(ledger[1]["decision_label"], "correct_skip")
        self.assertEqual(ledger[0]["chosen_utility"], ledger[0]["counterfactual_utility"] - ledger[0]["false_forgetting_cost"])

    def test_all_strategies_and_fixed_budget(self):
        cases = generate_cases(240, seed=31)
        model = fit_dynamic_q(cases)
        knots = fit_isotonic_calibrator(cases, model)
        for strategy in ("always_read", "never_read", "dynamic_q", "oracle"):
            ledger, summary = run_strategy(cases, strategy, model, knots)
            self.assertEqual(summary["budget_per_case"], 1)
            self.assertEqual(len(ledger), 240)
            self.assertTrue(all(r["reads_used"] <= 1 for r in ledger))
        always, _ = run_strategy(cases, "always_read", model)
        never, _ = run_strategy(cases, "never_read", model)
        self.assertEqual(sum(r["reads_used"] for r in always), 240)
        self.assertEqual(sum(r["reads_used"] for r in never), 0)

    def test_run_writes_status_and_replayable_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_experiment(tmp, n=160, seed=7)
            self.assertEqual(summary["status"], "PARTIAL")
            self.assertTrue(summary["synthetic_only"])
            ledger_path = Path(tmp) / "counterfactual_ledger.jsonl"
            self.assertTrue(ledger_path.exists())
            rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 160 * 4)
            self.assertEqual(summary["ledger_sha256"], canonical_hash(rows))
            self.assertTrue((Path(tmp) / "case_audit.jsonl").exists())
            self.assertTrue((Path(tmp) / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
