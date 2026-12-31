import json, unittest
from pathlib import Path
from run_exp04 import PATHS, run

class FourPathTests(unittest.TestCase):
    def test_paths_and_strategies(self):
        r = run()
        self.assertEqual(set(r["paths"]), set(PATHS))
        self.assertEqual(len(r["strategies"]), 3)
        by = {x["strategy"]: x for x in r["strategies"]}
        self.assertEqual(by["cascade_retraction"]["revocation_leakage"], 0.0)
        self.assertEqual(by["cascade_retraction"]["derived_residue_rate"], 0.0)
        self.assertGreater(by["append_only"]["revocation_leakage"], 0.0)

    def test_neighbor_retention(self):
        r = run()
        for row in r["strategies"]:
            self.assertGreaterEqual(row["neighbor_retention"], 0.0)
            self.assertLessEqual(row["neighbor_retention"], 1.0)

    def test_status_is_partial(self):
        self.assertEqual(run()["status"], "PARTIAL")
        self.assertTrue(run()["blocked"])

if __name__ == "__main__":
    unittest.main()
