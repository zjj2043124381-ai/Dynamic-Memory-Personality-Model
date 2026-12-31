import json
import unittest
from pathlib import Path

import run_exp06


class R5Exp06Test(unittest.TestCase):
    def test_no_oracle_policy_contract(self):
        report = run_exp06.run()
        self.assertEqual(report["status"], "PARTIAL")
        self.assertIn("env_shift", report["policy_does_not_observe"])
        self.assertIn("user_shift", report["policy_does_not_observe"])
        self.assertEqual(set(report["results"]), {"stable", "environment_change", "user_change", "both_changes"})

    def test_all_arms_have_metrics_and_budget(self):
        report = run_exp06.run()
        for condition in report["results"].values():
            for arm, metrics in condition["arms"].items():
                self.assertIn("test_logloss", metrics)
                self.assertGreaterEqual(metrics["test_logloss"], 0.0)
                self.assertGreaterEqual(metrics["reads"], 0)
                if arm == "dynamic_separated":
                    self.assertLessEqual(metrics["reads"], report["n_users"] * report["read_budget"])


if __name__ == "__main__":
    unittest.main()
