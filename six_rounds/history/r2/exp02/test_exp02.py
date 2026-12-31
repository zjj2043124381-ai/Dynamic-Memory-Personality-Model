import json, unittest
from pathlib import Path
from run_exp02 import run

class TestExp02(unittest.TestCase):
    def test_deterministic_and_heads(self):
        a=run(); b=run(); self.assertEqual(a,b)
        self.assertEqual(set(a["heads"]),{"incremental_value","false_forgetting_cost","false_restoration_cost"})
    def test_status_and_split(self):
        a=run(); self.assertEqual(a["status"],"PARTIAL"); self.assertTrue(a["synthetic_only"])
        self.assertEqual(a["split"]["train"]+a["split"]["test"],4000)
    def test_policy_shape(self):
        a=run(); p=a["policies"]["joint_cost_sensitive"]
        self.assertGreaterEqual(p["oracle_upper_bound"],p["mean_net_value"])
        self.assertEqual(sum(p["actions"].values()),1200)

if __name__ == "__main__": unittest.main()
