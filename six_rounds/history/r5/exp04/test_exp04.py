import json
import unittest
from pathlib import Path
import run_exp04

class TestSharedDagRevocation(unittest.TestCase):
    def test_monotonic_sequence_and_status(self):
        report = run_exp04.run()
        self.assertEqual(report["status"], "PARTIAL")
        for result in report["strategies"].values():
            self.assertEqual(len(result["steps"]), 3)
            self.assertEqual([s["step"] for s in result["steps"]], [1, 2, 3])

    def test_cascade_removes_leakage_but_costs_recompute(self):
        report = run_exp04.run()
        cascade = report["strategies"]["cascade_retraction"]
        append = report["strategies"]["append_only"]
        self.assertEqual(cascade["final"]["leak_rate"], 0.0)
        self.assertGreater(append["final"]["leak_rate"], 0.0)
        self.assertGreater(cascade["total_recompute_nodes"], 0)

    def test_new_learning_and_neighbour_metrics_present(self):
        report = run_exp04.run()
        for result in report["strategies"].values():
            for step in result["steps"]:
                self.assertIn("new_learning", step)
                self.assertIn("neighbor_retention", step)
                self.assertGreaterEqual(step["new_learning"], 0.0)
                self.assertLessEqual(step["new_learning"], 1.0)

if __name__ == "__main__":
    unittest.main()
