import hashlib, json, subprocess, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent

class EvidenceManifestV2Tests(unittest.TestCase):
    def test_manifest_schema_and_status(self):
        p = subprocess.run([sys.executable, "run_exp09.py", "--verify"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        m = json.loads((ROOT / "evidence_manifest_v2.json").read_text(encoding="utf-8"))
        for key in ("manifest_version", "run_id", "seed", "budget", "runtime", "inputs", "outputs", "replay", "files", "rust", "status"):
            self.assertIn(key, m)
        self.assertEqual(m["manifest_version"], "evidence-manifest.v2")
        self.assertEqual(m["status"], "PARTIAL")
        self.assertTrue(m["budget"]["within_budget"])

    def test_replay_is_independent_and_hash_stable(self):
        m = json.loads((ROOT / "evidence_manifest_v2.json").read_text(encoding="utf-8"))
        self.assertTrue(m["replay"]["independent_replay_equal"])
        self.assertEqual(m["replay"]["replay_a_sha256"], m["replay"]["replay_b_sha256"])
        self.assertEqual(m["outputs"]["trace_sha256"], m["replay"]["replay_a_sha256"])

    def test_file_hashes_and_blocked_rust(self):
        m = json.loads((ROOT / "evidence_manifest_v2.json").read_text(encoding="utf-8"))
        for name, record in m["files"].items():
            data = (ROOT / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), record["sha256"])
        self.assertIn(m["rust"]["compile_status"], {"BLOCKED", "NOT_RUN"})
        self.assertIn("rust_compile_BLOCKED", m["limits"])

if __name__ == "__main__":
    unittest.main()
