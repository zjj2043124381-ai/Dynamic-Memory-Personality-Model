import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import run_exp02


class TestCVaRRiskPolicy(unittest.TestCase):
    def test_policy_is_fitted_before_holdout(self):
        out = run_exp02.simulate()
        self.assertTrue(out["metadata"]["participant_holdout"])
        self.assertTrue(out["metadata"]["time_holdout"])
        self.assertTrue(out["metadata"]["generator_holdout"])
        self.assertTrue(out["metadata"]["threshold_frozen_on_train_A"])

    def test_all_generators_and_metrics_present(self):
        out = run_exp02.simulate()
        self.assertEqual(set(out["results"]), {"A", "B", "C", "D"})
        for gen, res in out["results"].items():
            for arm in ("no_memory", "full_read", "mean_only", "risk_cvar"):
                self.assertIn("cvar10_loss", res[arm])
                self.assertIn("worst10_mean_loss", res[arm])
                self.assertIn("service_coverage", res[arm])
                self.assertEqual(res[arm]["status"], "PARTIAL")

    def test_deterministic_replay(self):
        a = json.dumps(run_exp02.simulate(), sort_keys=True)
        b = json.dumps(run_exp02.simulate(), sort_keys=True)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()


