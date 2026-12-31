import json, unittest
from pathlib import Path
from run_exp02 import simulate

class RiskCappedCrossGeneratorTests(unittest.TestCase):
    def test_generators_and_arms_present(self):
        result = simulate()
        self.assertEqual(set(result["results"]), {"A", "B", "C"})
        for gen in result["results"].values():
            self.assertIn("risk_capped", gen)
            self.assertIn("worst10_mean_loss", gen["risk_capped"])

    def test_budget_and_status(self):
        result = simulate()
        self.assertTrue(result["metadata"]["thresholds_frozen_on_train_A"])
        for gen in result["results"].values():
            for arm in ("no_memory", "full_read", "risk_capped", "mean_only"):
                self.assertLessEqual(gen[arm]["mean_reads"], 8)
                self.assertEqual(gen[arm]["status"], "PARTIAL")

    def test_cross_generator_is_explicitly_partial(self):
        result = simulate()
        self.assertTrue(result["metadata"]["synthetic_only"])
        self.assertIn("cross_generator_is_synthetic", result["metadata"]["blockers"])

if __name__ == "__main__":
    unittest.main()
