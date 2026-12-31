import json
import unittest
from pathlib import Path
from run_exp01 import run


class CrossGeneratorTest(unittest.TestCase):
    def test_leave_one_out_and_arms(self):
        result = run()
        self.assertEqual(len(result["cases"]), 4 * 2 * 3)
        for case in result["cases"].values():
            self.assertTrue(case["train_generators"])
            self.assertNotIn(case["train_generators"], [None])
            self.assertIn("full_read", case["test"])
            self.assertIn("risk_capped", case["test"])
            self.assertIn("selector", case["test"])


if __name__ == "__main__":
    unittest.main()
