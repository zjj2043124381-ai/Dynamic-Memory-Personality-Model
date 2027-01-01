import json, tempfile, unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from leakage_audit import audit

class LeakageAuditTests(unittest.TestCase):
    def _manifest(self, path, overlap=False):
        persons = [{"person_id":"person_a","split":"train"},{"person_id":"person_b","split":"holdout"}]
        if overlap: persons.append({"person_id":"person_a","split":"holdout"})
        rows = [{"record_id":"record_1","person_ids":["person_a"],"event_digest":"e1","outcome_in_manifest":False}]
        payload = {"person_ledger":persons,"observations":rows,"split":{"shared_person_count":0}}
        path.write_text(json.dumps(payload),encoding="utf-8")
    def test_clean_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"m.json"; self._manifest(p); r=audit(p); self.assertTrue(r["checks"]["person_disjoint"]); self.assertEqual(r["failures"],[]); self.assertEqual(r["release_gate"],"BLOCKED")
    def test_overlap_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"m.json"; self._manifest(p,True); r=audit(p); self.assertIn("person_disjoint",r["failures"])
if __name__ == "__main__": unittest.main()

