import json
import subprocess
import sys
import unittest
from pathlib import Path

import run_exp08


class EvidenceManifestTests(unittest.TestCase):
    def test_exact_budget_is_partial(self):
        self.assertEqual(run_exp08.budget_gate(run_exp08.make_events(32)), "PARTIAL")

    def test_over_budget_is_blocked(self):
        with self.assertRaises(ValueError):
            run_exp08.budget_gate(run_exp08.make_events(33))

    def test_manifest_and_replay(self):
        manifest = run_exp08.run()
        self.assertEqual(manifest["status"], "PARTIAL")
        self.assertTrue(manifest["budget"]["within_budget"])
        self.assertEqual(run_exp08.verify()["replay_match"], True)

    def test_subprocess_verify(self):
        proc = subprocess.run([sys.executable, "run_exp08.py", "--verify"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True)
        result = json.loads(proc.stdout)
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "PARTIAL")


if __name__ == "__main__":
    unittest.main()

