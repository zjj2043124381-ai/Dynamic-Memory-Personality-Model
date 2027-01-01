import json
import tempfile
import unittest
from pathlib import Path
from source_version_audit import audit

class SourceVersionTests(unittest.TestCase):
    def test_snapshot_is_hashed_but_version_is_blocked(self):
        fixture = {"load": {"archive_sha256": "a" * 64, "parsed_rows": 14297}, "audit": {"dialogue_count": 1030, "speaker_count": 846}}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r30.json"
            p.write_text(json.dumps(fixture), encoding="utf-8")
            out = audit(p)
        self.assertEqual(out["status"], "PARTIAL")
        self.assertEqual(out["release_gate"], "BLOCKED")
        self.assertFalse(out["source_version_identified"])
        self.assertTrue(out["stats_match_documentation"])
        self.assertFalse(out["license_review"]["current_terms_rechecked"])

if __name__ == "__main__": unittest.main()

