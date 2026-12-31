import json
import unittest
from pathlib import Path
from run_exp01 import run


class CrossGeneratorRiskTest(unittest.TestCase):
    def test_grid_and_status(self):
        result = run()
        self.assertEqual(len(result["cases"]), 27)
        self.assertEqual(result["metadata"]["status"], "PARTIAL")
        for row in result["cases"].values():
            self.assertIn("risk_capped", row)
            self.assertIn("selector", row)

    def test_equal_budget(self):
        result = run()
        for row in result["cases"].values():
            for arm in ("full_read", "risk_capped", "selector"):
                self.assertLessEqual(row[arm]["mean_reads"], 12.0)


if __name__ == "__main__":
    unittest.main()
