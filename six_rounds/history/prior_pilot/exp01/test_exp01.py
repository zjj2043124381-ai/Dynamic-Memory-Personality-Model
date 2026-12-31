import hashlib
import json
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_exp01


class Exp01Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = run_exp01.run()
        cls.manifest_path = HERE / "manifest.json"

    def test_status_is_strictly_blocked(self):
        self.assertEqual(self.summary["status"], "BLOCKED")
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "BLOCKED")

    def test_fixed_seed_and_budget(self):
        design = self.summary["design"]
        self.assertEqual(design["seed"], 20261231)
        self.assertEqual(design["read_budget"], 4)
        self.assertEqual(design["queries"], 12)

    def test_all_arms_are_paired_and_costed(self):
        names = {row["arm"] for row in self.summary["arms"]}
        self.assertEqual(names, {"no_memory", "query_value_equal_budget",
                                 "window_equal_budget", "dynamic_q_recurrent"})
        for row in self.summary["arms"]:
            self.assertIn("delta_log_loss_vs_no_memory", row)
            self.assertIn("latency_units", row)
            self.assertLessEqual(row["read_calls"], 4)

    def test_zero_cost_control(self):
        control = next(row for row in self.summary["arms"] if row["arm"] == "no_memory")
        self.assertEqual(control["read_calls"], 0)
        self.assertEqual(control["records_scanned"], 0)
        self.assertEqual(control["latency_units"], 0)

    def test_selection_paths_have_no_outcomes(self):
        payload = json.loads((HERE / "selection_paths.json").read_text(encoding="utf-8"))
        for rows in payload["arms"].values():
            for row in rows:
                self.assertNotIn("outcome", row)
                self.assertNotIn("label", row)

    def test_manifest_hash_and_output_hashes(self):
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(payload["manifest_hash"])
        for name, expected in payload["outputs"].items():
            digest = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            self.assertEqual(digest, expected)

    def test_shared_source_hashes_are_unchanged(self):
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        source_paths = {
            "retrieval_baseline.py": run_exp01.BASELINE_PATH,
            "experiment_manifest.py": run_exp01.MANIFEST_PATH,
        }
        for name, expected in payload["inputs"].items():
            self.assertEqual(hashlib.sha256(source_paths[name].read_bytes()).hexdigest(), expected)

    def test_replay_is_deterministic(self):
        first = (HERE / "summary.json").read_bytes()
        run_exp01.run()
        second = (HERE / "summary.json").read_bytes()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
