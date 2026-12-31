import json, subprocess, sys, unittest
from pathlib import Path

ROOT = Path(__file__).parent
LEDGER = Path(r"r2\exp05\out\observed_person_grouped_ledger.jsonl")
OUT = ROOT / "out"

class TestExp09(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run([sys.executable, str(ROOT / "run_exp09.py"), str(LEDGER), str(OUT)], check=True)
        cls.summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        cls.schema = json.loads((OUT / "schema_validation.json").read_text(encoding="utf-8"))

    def test_grouped_splits_and_holdout(self):
        self.assertEqual(set(self.summary["splits"]), {"speaker", "component", "source"})
        for name, stats in self.summary["splits"].items():
            self.assertEqual(stats["group_overlap"], 0)
            if name == "source":
                # The public archive has one source label, so a source holdout
                # is structurally impossible and must remain an explicit
                # limitation rather than being fabricated.
                self.assertEqual(stats["groups"], 1)
                self.assertEqual(stats["holdout_rows"], 0)
            else:
                self.assertGreater(stats["holdout_rows"], 0)

    def test_row_negative_control_is_leaky(self):
        self.assertGreater(self.summary["negative_control"]["person_overlap"], 0)

    def test_schema_observed_valid_and_negatives_rejected(self):
        self.assertTrue(self.schema["observed"]["valid"])
        self.assertTrue(all(not valid for valid in self.summary["schema_negative_controls"].values()))

    def test_status_not_pass(self):
        self.assertEqual(self.summary["status"], "PARTIAL")
        self.assertEqual(self.summary["paired_future_status"], "BLOCKED")
        self.assertEqual(self.summary["withdrawal_status"], "PARTIAL/BLOCKED")

if __name__ == "__main__":
    unittest.main()
