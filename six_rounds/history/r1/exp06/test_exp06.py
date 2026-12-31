import json, unittest
from pathlib import Path
from run_exp06 import run

class Exp06Test(unittest.TestCase):
    def test_deterministic_and_status(self):
        a = run(seed=20261231, n_seeds=3); b = run(seed=20261231, n_seeds=3)
        self.assertEqual(a["summary"], b["summary"]); self.assertEqual(a["status"], "PARTIAL")
    def test_all_arms_and_metrics(self):
        r = run(seed=20261231, n_seeds=3); self.assertEqual(len(r["summary"]), 5)
        for row in r["summary"]:
            self.assertIn("mean_reward", row); self.assertGreaterEqual(row["mean_accuracy"], 0.0); self.assertLessEqual(row["mean_accuracy"], 1.0)
    def test_restore_trace_has_change_events(self):
        trace = json.loads((Path(__file__).parent / "trace_seed.json").read_text())
        self.assertTrue(any(x["event"] == "change_b" for x in trace["trace"]))
        self.assertTrue(any(x["event"] == "change_a" for x in trace["trace"]))

if __name__ == "__main__": unittest.main()
