import json, unittest
from pathlib import Path
import run_exp03

class Exp03Tests(unittest.TestCase):
    def test_grid_and_status(self):
        result = run_exp03.run()
        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(len(result["cost_grid"]), 27)
        self.assertEqual(len(result["shifted_cost_grid"]), 27)
    def test_budget_actions(self):
        result = run_exp03.run()
        for row in result["cost_grid"]:
            self.assertEqual(sum(row["actions"].values()), 1080)

if __name__ == "__main__": unittest.main()
