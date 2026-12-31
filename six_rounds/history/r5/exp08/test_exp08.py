import json, subprocess, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent
RUN = [sys.executable, str(ROOT / "run_exp08.py")]
class EvidenceGateTests(unittest.TestCase):
    def setUp(self):
        subprocess.run(RUN, cwd=ROOT, check=True, capture_output=True, text=True)
    def test_manifest_has_required_fields_and_partial(self):
        m = json.loads((ROOT / "evidence_manifest_v2.json").read_text(encoding="utf-8"))
        for key in ("run_id", "status", "seed", "budget", "runtime", "inputs", "outputs", "replay", "tests"): self.assertIn(key, m)
        self.assertEqual(m["status"], "PARTIAL"); self.assertTrue(m["budget"]["within_budget"])
    def test_budget_boundary_32_is_allowed(self):
        subprocess.run(RUN + ["--events", "32"], cwd=ROOT, check=True, capture_output=True, text=True)
        m = json.loads((ROOT / "evidence_manifest_v2.json").read_text(encoding="utf-8")); self.assertEqual(m["status"], "PARTIAL"); self.assertTrue(m["budget"]["within_budget"])
    def test_budget_33_is_blocked(self):
        subprocess.run(RUN + ["--events", "33"], cwd=ROOT, check=True, capture_output=True, text=True)
        m = json.loads((ROOT / "evidence_manifest_v2.json").read_text(encoding="utf-8")); self.assertEqual(m["status"], "BLOCKED"); self.assertFalse(m["budget"]["within_budget"])
    def test_cross_process_replay_and_verify(self):
        subprocess.run(RUN, cwd=ROOT, check=True, capture_output=True, text=True)
        p = subprocess.run(RUN + ["--verify"], cwd=ROOT, check=False, capture_output=True, text=True); self.assertEqual(p.returncode, 0, p.stdout + p.stderr); self.assertIn('"ok": true', p.stdout)
if __name__ == "__main__": unittest.main()
