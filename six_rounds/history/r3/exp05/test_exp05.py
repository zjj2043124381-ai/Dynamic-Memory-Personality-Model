import json, subprocess, sys, unittest
from pathlib import Path

ROOT=Path(__file__).parent
LEDGER=Path(r"r2\exp05\out\observed_person_grouped_ledger.jsonl")
OUT=ROOT/"out"
class TestExp05(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run([sys.executable,str(ROOT/"run_exp05.py"),str(LEDGER),str(OUT)],check=True)
        cls.summary=json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    def test_three_splits_exist(self):
        self.assertEqual(set(self.summary["splits"]),{"speaker","component","source"})
        for name in self.summary["splits"]:
            self.assertEqual(self.summary["splits"][name]["group_overlap"],0)
            self.assertGreater(self.summary["splits"][name]["holdout_rows"],0)
    def test_negative_control_is_leaky(self):
        self.assertGreater(self.summary["negative_control"]["person_overlap"],0)
    def test_status_is_not_pass(self):
        self.assertEqual(self.summary["status"],"PARTIAL")
        self.assertEqual(self.summary["paired_future_status"],"BLOCKED")
        self.assertEqual(self.summary["withdrawal_status"],"PARTIAL/BLOCKED")
if __name__=="__main__": unittest.main()
