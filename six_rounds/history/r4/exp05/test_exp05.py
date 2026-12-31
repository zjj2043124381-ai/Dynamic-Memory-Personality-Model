import json
import subprocess
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run([sys.executable, str(HERE / "run_exp05.py")], cwd=HERE, check=True, capture_output=True, text=True)
        cls.rows = json.loads((HERE / "results.json").read_text(encoding="utf-8"))

    def test_five_rho_levels_and_fixed_agents(self):
        self.assertEqual([r["rho"] for r in self.rows], [0.0, 0.25, 0.5, 0.75, 1.0])
        for r in self.rows:
            self.assertEqual(r["n_agents"], 6)
            self.assertEqual(len(r["prompts"]), 6)
            self.assertEqual(r["status"], "PARTIAL")

    def test_transcripts_have_prompt_and_version(self):
        for r in self.rows:
            self.assertGreater(r["judge_transcript_count"], 0)
            self.assertTrue(all("judge_prompt" in t and "decision" in t for t in r["judge_transcripts"]))

    def test_cost_and_metrics_are_finite(self):
        for r in self.rows:
            for m in r["metrics"].values():
                self.assertGreater(m["cost_units"], 0)
                self.assertGreaterEqual(m["accuracy"], 0.0)
                self.assertLessEqual(m["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
