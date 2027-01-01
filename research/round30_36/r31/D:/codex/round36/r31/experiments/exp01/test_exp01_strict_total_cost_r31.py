import json, unittest
import exp01_strict_total_cost_r31 as exp

class StrictCostRound31Tests(unittest.TestCase):
    def test_eight_policies_and_status(self):
        result = exp.run()
        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(result["release_gate"], "BLOCKED")
        self.assertEqual(len(result["policies"]), 8)
        self.assertTrue(result["charged_cost_comparable"])

    def test_required_ledger_components(self):
        row = exp.run()["policies"][0]
        for key in ("mean_reads", "mean_payload_bytes", "mean_persistent_write_bytes", "mean_recovery_steps", "mean_queue_wait_units", "mean_cpu_cycles", "mean_wall_time_us", "worst_individual_loss", "budget_violations", "charged_cost", "padding_units"):
            self.assertIn(key, row)

    def test_deterministic_and_no_future_features(self):
        a, b = exp.run(), exp.run()
        self.assertEqual(a["future_hashes"], b["future_hashes"])
        self.assertFalse(a["future_features_used"])
        self.assertFalse(a["cost_contract"]["wall_clock_equal"])
        self.assertFalse(a["cost_contract"]["hardware_equal"])

    def test_raw_cost_gap_is_reported(self):
        result = exp.run()
        means = [r["mean_raw_cost"] for r in result["policies"]]
        self.assertGreater(max(means) - min(means), 0.0)
        self.assertTrue(all(r["charged_cost"] >= r["mean_raw_cost"] for r in result["policies"]))

if __name__ == "__main__":
    unittest.main()


