import json, unittest
from pathlib import Path
import run_exp10

class Exp10Tests(unittest.TestCase):
    def test_deterministic(self):
        a = run_exp10.run(); b = run_exp10.run()
        self.assertEqual(a, b)
    def test_status_and_blockers(self):
        r = run_exp10.run()
        self.assertEqual(r["status"], "PARTIAL")
        self.assertIn("simulation_gap_not_closed", r["blockers"])
    def test_double_holdout_protocol(self):
        r = run_exp10.run()
        self.assertEqual(r["train_persons"], 120)
        self.assertEqual(r["heldout_task"], 3)
        self.assertEqual(r["adapt_events"], 8)
    def test_separate_metrics(self):
        r = run_exp10.run()
        self.assertIn("behavior_prediction", r)
        self.assertIn("persistent_personality_identification", r)
        self.assertNotEqual(r["behavior_prediction"]["seen_person_heldout_task_logloss"], {})
    def test_surface_model_has_no_identity(self):
        r = run_exp10.run()
        self.assertEqual(r["persistent_personality_identification"]["unseen_surface_only_trait_corr"], 0.0)
    def test_replay_manifest(self):
        run_exp10.run()
        p = Path(__file__).with_name("runtime_seed_budget_replay.json")
        data = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(data["run_id"], "r2-exp10-20270102")
        self.assertEqual(data["status"], "PARTIAL")

if __name__ == "__main__":
    unittest.main()
