from pathlib import Path
import json, sys, unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_exp09

class TestExp09(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=run_exp09.main()
    def test_budget_and_count(self):
        self.assertEqual(self.out["seed"], run_exp09.SEED)
        self.assertEqual(self.out["budget"]["events"], run_exp09.N_EVENTS)
        self.assertTrue(self.out["budget"]["within_budget"])
    def test_replay_hash_stable(self):
        rows=run_exp09.make_events()
        self.assertEqual(run_exp09.replay(rows), run_exp09.replay(rows))
        self.assertEqual(self.out["input_sha256"], run_exp09.sha(rows))
    def test_report_state(self):
        self.assertEqual(self.out["status"], "PARTIAL")
        self.assertIn(self.out["rust"]["compile_status"], {"BLOCKED","NOT_RUN"})
    def test_parent_chain(self):
        rows=run_exp09.make_events(3,5)
        self.assertIsNone(rows[0]["parent_id"])
        self.assertEqual(rows[2]["parent_id"], rows[1]["event_id"])

if __name__ == "__main__":
    unittest.main()
