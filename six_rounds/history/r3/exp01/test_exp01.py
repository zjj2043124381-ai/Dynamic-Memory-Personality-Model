import json, unittest
from pathlib import Path
import run_exp01

class MechanismSelectorTests(unittest.TestCase):
    def test_deterministic(self):
        a = run_exp01.run(seed=20270103, n_seeds=2)
        b = run_exp01.run(seed=20270103, n_seeds=2)
        self.assertEqual(a["sha256"], b["sha256"])

    def test_budget_and_arms(self):
        report = run_exp01.run(seed=20270103, n_seeds=2, read_budget=8)
        self.assertEqual(set(report["arms"]), set(run_exp01.ARMS))
        self.assertTrue(all(r["reads"] <= 8 for r in report["results"]))

    def test_status_is_partial(self):
        report = run_exp01.run(seed=20270103, n_seeds=1)
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["evidence"], "synthetic_only")

if __name__ == "__main__":
    unittest.main()
