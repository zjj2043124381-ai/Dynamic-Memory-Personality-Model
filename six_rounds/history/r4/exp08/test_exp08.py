import json, unittest
from pathlib import Path
import run_exp08

class Exp08Tests(unittest.TestCase):
    def test_valid_budget_and_replay(self):
        rows = run_exp08.make_events(n=run_exp08.MAX_EVENTS)
        self.assertTrue(run_exp08.validate_budget(rows)["within_budget"])
        self.assertEqual(run_exp08.replay_a(rows), run_exp08.replay_b(rows))
    def test_over_budget_rejected(self):
        with self.assertRaises(ValueError): run_exp08.validate_budget(run_exp08.make_events(n=run_exp08.MAX_EVENTS + 1))
    def test_manifest_verify(self):
        manifest = run_exp08.main(verify=True)
        self.assertEqual(manifest["status"], "PARTIAL")
        self.assertTrue(manifest["replay"]["independent_replay_equal"])
        self.assertIn("expected", manifest["negative_budget_test"])
    def test_cleanup_report(self):
        run_exp08.main()
        report = json.loads((Path(__file__).parent / "cleanup_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["unique_inputs_retained"])
        self.assertIn("__pycache__", report["safe_patterns"])
if __name__ == "__main__": unittest.main()
