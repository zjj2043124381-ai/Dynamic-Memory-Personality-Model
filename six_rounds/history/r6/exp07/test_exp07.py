import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = Path(r"inputs/casino_observed_manifest.json")


class Exp07Tests(unittest.TestCase):
    def test_run_and_four_holdouts(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            p = subprocess.run([sys.executable, str(HERE / "run_exp07.py"), str(INPUT), str(out)],
                               cwd=HERE, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "PARTIAL")
            self.assertEqual(summary["paired_future_status"], "BLOCKED")
            self.assertEqual(set(summary["observed_splits"]), {"person", "speaker", "component", "source", "time"})
            self.assertTrue((out / "synthetic_longitudinal.jsonl").exists())

    def test_negative_controls_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            subprocess.check_call([sys.executable, str(HERE / "run_exp07.py"), str(INPUT), str(out)], cwd=HERE)
            data = json.loads((out / "schema_validation.json").read_text(encoding="utf-8"))
            controls = data["negative_controls"]
            for key in ["duplicate_id", "missing_source", "unknown_parent", "empty_person_ids", "invalid_archive_hash", "missing_event_ts"]:
                self.assertFalse(controls[key]["valid"], key)


if __name__ == "__main__":
    unittest.main()
